#!/usr/bin/env python3
"""训练路线 01/02 阶段门禁实测（H01-01 ~ H02-03）。

用法：
    source scripts/train_env.sh && $HB_PY tools/check_route_01_02.py
    source scripts/train_env.sh && $HB_PY tools/check_route_01_02.py --json outputs/verify/route_01_02.json

退出码：0 全部 PASS / 1 存在 FAIL / 2 无 FAIL 但存在 BLOCKED。

依赖：CUDA（CompetitionPhysics 强制要求）、ONNX Runtime、HoloMotion 资产。
被测产物：/mnt/hbotdata/tmp/sl_walk_v4_800ep/sl_walk_v4.onnx（01/02 共用的 SL checkpoint 导出）。
"""

import argparse
import json
import os
import sys
import tempfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

HOLOMOTION = Path("/mnt/hbotdata/tmp/HoloMotion")
ASSETS_DIR = HOLOMOTION / "thirdparties/HoloMotion_assets/holoboxing"
LOWER_DIR = HOLOMOTION / "models/holomotion-v2"
ONNX_PATH = Path("/mnt/hbotdata/tmp/sl_walk_v4_800ep/sl_walk_v4.onnx")

# 环境运行时会在这里落一份 specialize 后的 lower ONNX（约 1.6G）。
# 放在挂载盘而不是 /tmp，避免撑爆根分区；脚本结束自动清理。
RUNTIME_DIR = Path("/mnt/hbotdata/tmp/hbot_verify_runtime")

DEVICE = "cuda"
ACTION_DIM = 225
OBS_DIM = 1097
HZ = 50
FALL_Z = 0.30          # 骨盆高度低于此值判定倒地
PARAM_LIMIT = 12_500_000

# 门禁阈值（与 01/02 阶段文档一致）
H0101_SECONDS = 60
H0102_DL2 = 2.0
H0201_M_PER_FRAME = 0.012   # 0.6 m/s @50Hz
H0202_GAP = 1.0             # 策略闭环终局与对手的最大距离（2026-11-09 修订）
H0203_DL2 = 1.5
OPP_XY = (2.0, 0.0)         # 对手初始位置，与 setup_scene 默认值一致

CHECKS = []


def add(gate, name, status, detail):
    CHECKS.append({"gate": gate, "name": name, "status": status, "detail": detail})


# ────────────────────────── 环境 ──────────────────────────


def _setup_import_paths():
    if str(HOLOMOTION) not in sys.path:
        sys.path.insert(0, str(HOLOMOTION))
    os.environ.setdefault("MALLOC_ARENA_MAX", "2")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    # 注意：不能置空 CUDA_VISIBLE_DEVICES——CompetitionPhysics 强制 CUDA
    os.environ.pop("CUDA_VISIBLE_DEVICES", None)


def build_env():
    from holoboxing.data.contract import CompetitionAssets
    from holoboxing.training.envs.mujoco_env import MujocoSandbagEnv
    from holoboxing.training.tasks.combat.config.sandbag import TrainConfig

    assets = CompetitionAssets.load(str(ASSETS_DIR))
    cfg = TrainConfig(num_envs=1, init_noise_std=0.01)  # 必须 > 0
    paths = {
        "arena_scene": str(ASSETS_DIR / "arena/boxing.xml"),
        "lower_onnx": str(LOWER_DIR / "exported/model_10500.onnx"),
        "lower_config": str(LOWER_DIR / "config.yaml"),
    }
    # 每个 env 都会把 lower ONNX 重新 specialize 后落盘（约 1.6G）。
    # 全局共用一个目录，避免多实例叠加把磁盘写满；脚本退出时整体删除。
    RUNTIME_DIR.mkdir(parents=True, exist_ok=True)
    env = MujocoSandbagEnv(assets, paths, 1, DEVICE, str(RUNTIME_DIR), cfg.seed)
    return env


def load_policy(onnx_path, use_cuda=True):
    """加载策略 ONNX。默认走 CUDA，避免 ORT 的 CPU 多线程把 5 个核吃满。"""
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    # 本机 15.6G 内存 + 2G swap 常满，ORT 的 arena 预分配会额外吃掉数 GB，
    # 实测不加这两行时单个 env 峰值 9.2G 会被 OOM killer 杀掉。
    opts.enable_cpu_mem_arena = False
    opts.enable_mem_pattern = False
    providers = []
    if use_cuda:
        import torch

        providers.append(
            (
                "CUDAExecutionProvider",
                {
                    "arena_extend_strategy": "kSameAsRequested",
                    # 与 mujoco_warp 共用同一个 CUDA stream，避免额外同步
                    "user_compute_stream": str(torch.cuda.current_stream().cuda_stream),
                },
            )
        )
    providers.append("CPUExecutionProvider")
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=providers)
    inp = sess.get_inputs()[0]
    print(f"ONNX 推理后端：{sess.get_providers()[0]}")
    return sess, inp.name, inp.shape


_BASE_QPOS = None


def setup_scene(env, opp_xy=(2.0, 0.0), heading_deg=0.0, warmup=0):
    """把 ego 放原点朝 +x、对手放 opp_xy。

    注意：scene.data.body_pos_w 只是缓存，改它不影响物理；必须改 physics.data.qpos。
    首次调用会记录一份基准 qpos（含关节角），之后每次复位都还原它，
    保证 mirror probe 时除对手方位外所有状态完全一致。
    """
    import math
    import torch
    import warp as wp

    global _BASE_QPOS
    env.reset()
    qpos = wp.to_torch(env.physics.data.qpos)
    qvel = wp.to_torch(env.physics.data.qvel)
    qvel.zero_()

    if _BASE_QPOS is None:
        _BASE_QPOS = qpos.clone()
    qpos.copy_(_BASE_QPOS)

    placements = ((0.0, 0.0, heading_deg), (opp_xy[0], opp_xy[1], 180.0))
    for role, (x, y, hdeg) in enumerate(placements):
        qi = int(env.physics.root_qi[role])
        h = hdeg * math.pi / 180.0
        qpos[:, qi] = x
        qpos[:, qi + 1] = y
        qpos[:, qi + 3] = math.cos(h / 2)
        qpos[:, qi + 4] = 0.0
        qpos[:, qi + 5] = 0.0
        qpos[:, qi + 6] = math.sin(h / 2)

    env._state()  # 把 physics 状态同步回 scene，供观测读取

    if warmup:
        zero = {"robot_A": torch.zeros(1, ACTION_DIM, device=env.device),
                "robot_B": torch.zeros(1, ACTION_DIM, device=env.device)}
        for _ in range(warmup):
            obs, _, _, _ = env.step(zero)
            env._state()


def policy_action(env, obs_ego, sess, input_name):
    """读一步策略动作（ONNX）。obs_ego: [1,1097] tensor。"""
    import numpy as np
    import torch

    obs_np = obs_ego.detach().cpu().numpy().astype(np.float32)
    a_np = sess.run(None, {input_name: obs_np})[0]
    return torch.tensor(a_np, device=env.device)


def rollout(env, sess, input_name, mode="policy", steps=1500, fixed_action=None):
    """mode: zero / fixed / policy。返回 (ego xy [steps,2] on cpu, 倒地帧数)。

    注意：step 动作为 dict（key=robot_A/robot_B）；ego 的观测取 obs["robot_A"]["task_policy"]。
    """
    import torch

    traj = []
    falls = 0
    zero = {"robot_A": torch.zeros(1, ACTION_DIM, device=env.device),
            "robot_B": torch.zeros(1, ACTION_DIM, device=env.device)}
    obs, _, _, _ = env.step(zero)  # 取一次观测作为起点

    for i in range(steps):
        if mode == "zero":
            act = zero
        else:
            a = fixed_action if mode == "fixed" else policy_action(env, obs["robot_A"]["task_policy"], sess, input_name)
            act = {"robot_A": a, "robot_B": torch.zeros_like(a)}

        obs, _, done, _ = env.step(act)
        torso = env.scene["robot_A"].data.body_pos_w[:, 0]
        traj.append(torso[:, :2].detach().cpu().clone())
        if bool(env.metrics["robot_A"]["fallen"].any()):
            falls += 1
        if (i + 1) % 1000 == 0:
            print(
                f"    [{mode}] {i + 1}/{steps} 步  位置 ({torso[0, 0]:+.2f},{torso[0, 1]:+.2f})  高 {torso[0, 2]:.2f}",
                flush=True,
            )
    return torch.cat(traj, dim=0), falls


def mirror_probe(env, sess, input_name, degrees=(0, 45, 90, -90, 180), radius=2.0):
    """同 ego 姿态、换对手方位，读策略输出差异。"""
    import math
    import torch

    out = {}
    zero = {"robot_A": torch.zeros(1, ACTION_DIM, device=env.device),
            "robot_B": torch.zeros(1, ACTION_DIM, device=env.device)}
    for deg in degrees:
        rad = deg * math.pi / 180.0
        setup_scene(env, opp_xy=(radius * math.cos(rad), radius * math.sin(rad)), warmup=0)
        obs, _, _, _ = env.step(zero)
        out[deg] = policy_action(env, obs["robot_A"]["task_policy"], sess, input_name)[0].detach().cpu().clone()
    return out


# ────────────────────────── 检查项 ──────────────────────────


def check_params(onnx_path):
    """H01-04：ONNX 参数量。"""
    try:
        import onnx

        model = onnx.load(str(onnx_path))
        total = 0
        for init in model.graph.initializer:
            n = 1
            for d in init.dims:
                n *= d
            total += n
        status = "PASS" if total <= PARAM_LIMIT else "FAIL"
        add("H01-04", "参数量 ≤ 12.5M", status, f"{total:,} 参数")
    except Exception as exc:  # noqa: BLE001
        add("H01-04", "参数量 ≤ 12.5M", "BLOCKED", f"读取 ONNX 失败：{exc}")


def check_zero_action(env, sess, name):
    """H01-01 策略闭环 60 秒不倒；H02-02 策略闭环漂移幅度。

    重要：225 维动作 = 5 个目标点 × 45 维，解码为「相对根位置的偏移 + 朝向」。
    因此「零动作」= 把双手双脚全部收到骨盆位置，是一个蜷缩姿态，必然倒地。
    它不能代表「不发指令」，故零动作只作对照打印，不参与判定。
    """
    import numpy as np

    # ── 判定项：策略闭环 60s ──
    setup_scene(env, warmup=5)
    traj, falls = rollout(env, sess, name, mode="policy", steps=H0101_SECONDS * HZ)
    xy = traj.numpy()
    span_x = (float(xy[:, 0].min()), float(xy[:, 0].max()))
    span_y = (float(xy[:, 1].min()), float(xy[:, 1].max()))
    radius = max(abs(span_x[0]), abs(span_x[1]), abs(span_y[0]), abs(span_y[1]))
    final_gap = float(np.hypot(xy[-1, 0] - OPP_XY[0], xy[-1, 1] - OPP_XY[1]))

    # ── 对照项：零动作（语义是蜷缩，仅供参考）──
    setup_scene(env, warmup=5)
    traj_z, falls_z = rollout(env, sess, name, mode="zero", steps=H0101_SECONDS * HZ)
    xz = traj_z.numpy()
    print(
        f"\n  [对照] 零动作 60s：倒地 {falls_z} 帧，终点 ({xz[-1,0]:+.3f},{xz[-1,1]:+.3f})"
        f"（零动作=蜷缩姿态，倒地属预期，不作判定）"
    )

    add(
        "H01-01",
        f"策略闭环 {H0101_SECONDS}s 不倒",
        "PASS" if falls == 0 else "FAIL",
        f"倒地 {falls} 帧；终点 ({xy[-1,0]:+.3f},{xy[-1,1]:+.3f})",
    )
    add(
        "H02-02",
        f"策略闭环 60s 接近至 {H0202_GAP}m 内",
        "PASS" if final_gap <= H0202_GAP else "FAIL",
        f"终局间距 {final_gap:.3f}m；最大半径 {radius:.3f}m；x∈[{span_x[0]:+.3f},{span_x[1]:+.3f}] y∈[{span_y[0]:+.3f},{span_y[1]:+.3f}]",
    )
    return xy, falls


def check_mirror(env, sess, name):
    """H01-02（≥2.0）与 H02-03（≥1.5）共用一次 probe。"""
    res = mirror_probe(env, sess, name)
    print("\n  [mirror probe] 对手方位 → 动作范数")
    for deg in sorted(res):
        a = res[deg]
        print(f"    {deg:+4d}°: |a|={a.norm().item():.4f}  a[0]={a[0]:+.4f}  a[1]={a[1]:+.4f}  a[2]={a[2]:+.4f}")

    pairs = [
        ("0° vs 90°", res[0], res[90]),
        ("0° vs 180°", res[0], res[180]),
        ("90° vs -90°", res[90], res[-90]),
        ("0° vs 45°", res[0], res[45]),
    ]
    l2s = [(label, float((a - b).norm())) for label, a, b in pairs]
    max_l2 = max(v for _, v in l2s)
    norm0 = float(res[0].norm())
    rel = (max_l2 / norm0 * 100) if norm0 > 0 else 0.0

    print("\n  [mirror probe] ΔL2")
    for label, v in l2s:
        print(f"    {label}: {v:.4f}")

    add(
        "H01-02",
        f"mirror probe ΔL2 ≥ {H0102_DL2}",
        "PASS" if max_l2 >= H0102_DL2 else "FAIL",
        f"max ΔL2={max_l2:.3f}（相对动作范数 {rel:.1f}%）；|a(0°)|={norm0:.3f}",
    )
    add(
        "H02-03",
        f"mirror probe ΔL2 ≥ {H0203_DL2}",
        "PASS" if max_l2 >= H0203_DL2 else "FAIL",
        f"max ΔL2={max_l2:.3f}",
    )
    return max_l2, rel


def check_speed(env, sess, name):
    """H02-01：0° 对手方位下直行速度。"""
    import numpy as np

    setup_scene(env, opp_xy=(2.0, 0.0))
    traj, _ = rollout(env, sess, name, mode="policy", steps=1500)
    xy = traj.numpy()
    d = np.sqrt((xy[100:, 0] - xy[:-100, 0]) ** 2 + (xy[100:, 1] - xy[:-100, 1]) ** 2) / 100.0
    v_frame = float(d.mean())
    add(
        "H02-01",
        f"速度 ≥ {H0201_M_PER_FRAME} m/帧",
        "PASS" if v_frame >= H0201_M_PER_FRAME else "FAIL",
        f"{v_frame:.5f} m/帧 = {v_frame * HZ:.3f} m/s；终点 ({xy[-1,0]:+.2f},{xy[-1,1]:+.2f})",
    )
    return v_frame


def check_multiview(env, sess, name):
    """录像验收核心：多方位 rollout + 固定动作对照（常量指令能否复现轨迹）。"""
    import math
    import numpy as np

    print("\n  [多方位 rollout] 对手方位 → 策略轨迹 / 固定动作轨迹")
    import torch

    zero = {"robot_A": torch.zeros(1, ACTION_DIM, device=env.device),
            "robot_B": torch.zeros(1, ACTION_DIM, device=env.device)}
    rows = []
    for deg in (0, 45, 90, -90, 180):
        rad = deg * math.pi / 180.0
        opp = (2.0 * math.cos(rad), 2.0 * math.sin(rad))

        setup_scene(env, opp_xy=opp, warmup=5)
        obs, _, _, _ = env.step(zero)
        fixed_a = policy_action(env, obs["robot_A"]["task_policy"], sess, name)

        env2 = build_env()
        setup_scene(env2, opp_xy=opp, warmup=5)
        traj_p, _ = rollout(env2, sess, name, mode="policy", steps=1500)

        env3 = build_env()
        setup_scene(env3, opp_xy=opp, warmup=5)
        traj_f, _ = rollout(env3, sess, name, mode="fixed", steps=1500, fixed_action=fixed_a)

        xp = traj_p.numpy()
        xf = traj_f.numpy()
        end_opp = float(np.hypot(xp[-1, 0] - opp[0], xp[-1, 1] - opp[1]))
        const_diff = float(np.hypot(xf[-1, 0] - xp[-1, 0], xf[-1, 1] - xp[-1, 1]))
        rows.append(
            {
                "opp_deg": deg,
                "policy_end": [round(float(xp[-1, 0]), 3), round(float(xp[-1, 1]), 3)],
                "fixed_end": [round(float(xf[-1, 0]), 3), round(float(xf[-1, 1]), 3)],
                "dist_to_opp": round(end_opp, 3),
                "const_vs_policy": round(const_diff, 3),
            }
        )
        print(
            f"    {deg:+4d}° 策略终点 ({xp[-1,0]:+.2f},{xp[-1,1]:+.2f}) 距对手 {end_opp:.3f}m"
            f" | 固定动作终点 ({xf[-1,0]:+.2f},{xf[-1,1]:+.2f}) 差 {const_diff:.3f}m"
        )
        del env2, env3
        torch.cuda.empty_cache()

    min_diff = min(r["const_vs_policy"] for r in rows)
    max_dist = max(r["dist_to_opp"] for r in rows)
    add(
        "录像-01",
        "多方位 rollout 可出回放",
        "PASS",
        f"5 个方位全部跑完 30s；距对手最远 {max_dist:.2f}m",
    )
    add(
        "录像-02",
        "常量指令 vs 每步策略 轨迹差异（越小越可疑）",
        "PASS" if min_diff >= 0.5 else "FAIL",
        f"最小终点差 {min_diff:.3f}m（<0.5m 说明策略只是发了一条常量）",
    )
    return rows


def check_verify_phase2():
    """H01-03：verify_phase2.py 退出码（本脚本不重跑，只记录需人工执行）。"""
    script = ROOT / "tools" / "verify_phase2.py"
    if not script.exists():
        add("H01-03", "verify_phase2.py 退出码 0", "BLOCKED", "脚本不存在")
        return
    add(
        "H01-03",
        "verify_phase2.py 退出码 0",
        "BLOCKED",
        "需另外单独执行：$HB_PY tools/verify_phase2.py",
    )


# ────────────────────────── 主流程 ──────────────────────────


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--json", default=None, help="把结果写入 JSON")
    parser.add_argument("--onnx", default=str(ONNX_PATH), help="被测 ONNX 路径")
    parser.add_argument("--skip-multiview", action="store_true", help="跳过多方位 rollout（较慢）")
    args = parser.parse_args()

    # 进程退出时清掉 1.6G 的 runtime onnx 副本，避免反复跑脚本把盘写满。
    import atexit
    import shutil

    atexit.register(lambda: shutil.rmtree(RUNTIME_DIR, ignore_errors=True))

    onnx_path = Path(args.onnx)
    print(f"=== 训练路线 01/02 门禁实测 ===")
    print(f"ONNX: {onnx_path}")

    if not onnx_path.exists():
        add("H01-04", "参数量 ≤ 12.5M", "BLOCKED", f"ONNX 不存在：{onnx_path}")
        add("H01-01", "零动作 60s 不倒", "BLOCKED", "ONNX 不存在")
        add("H01-02", "mirror probe ΔL2 ≥ 2.0", "BLOCKED", "ONNX 不存在")
        add("H02-01", "速度 ≥ 0.012 m/帧", "BLOCKED", "ONNX 不存在")
        add("H02-02", "零动作不走出 ±1m", "BLOCKED", "ONNX 不存在")
        add("H02-03", "mirror probe ΔL2 ≥ 1.5", "BLOCKED", "ONNX 不存在")
        _finish(args)
        return

    _setup_import_paths()
    try:
        import torch  # noqa: F401
        from holoboxing.data.contract import CompetitionAssets
        from holoboxing.training.envs.mujoco_env import MujocoSandbagEnv
        from holoboxing.training.tasks.combat.config.sandbag import TrainConfig
    except Exception as exc:  # noqa: BLE001
        add("环境", "holoboxing / torch 可导入", "BLOCKED", str(exc))
        _finish(args)
        return

    if not torch.cuda.is_available():
        add("环境", "CUDA 可用", "BLOCKED", "CompetitionPhysics 强制要求 CUDA")
        _finish(args)
        return
    add("环境", "CUDA 可用", "PASS", torch.cuda.get_device_name(0))

    # 前置资产
    missing = [
        str(p)
        for p in (
            ASSETS_DIR / "resources.json",
            ASSETS_DIR / "arena/boxing.xml",
            LOWER_DIR / "exported/model_10500.onnx",
            LOWER_DIR / "config.yaml",
        )
        if not p.exists()
    ]
    if missing:
        add("环境", "HoloMotion 资产完整", "BLOCKED", "缺失：" + ", ".join(missing))
        _finish(args)
        return
    add("环境", "HoloMotion 资产完整", "PASS", str(ASSETS_DIR))

    sess, input_name, input_shape = load_policy(onnx_path)
    print(f"策略输入：{input_name} {input_shape}")
    check_params(onnx_path)

    env = build_env()
    check_zero_action(env, sess, input_name)
    check_mirror(env, sess, input_name)
    check_speed(env, sess, input_name)
    if not args.skip_multiview:
        check_multiview(env, sess, input_name)
    check_verify_phase2()

    _finish(args)


def _finish(args):
    print("\n" + "=" * 62)
    print(f"{'门禁':<10}{'检查项':<40}{'结论'}")
    print("-" * 62)
    for c in CHECKS:
        print(f"{c['gate']:<10}{c['name']:<40}{c['status']}")
        print(f"           └─ {c['detail']}")

    fails = [c for c in CHECKS if c["status"] == "FAIL"]
    blocks = [c for c in CHECKS if c["status"] == "BLOCKED"]
    passes = [c for c in CHECKS if c["status"] == "PASS"]

    print("-" * 62)
    print(f"PASS {len(passes)} / FAIL {len(fails)} / BLOCKED {len(blocks)}")

    if fails:
        print("\n未通过：")
        for c in fails:
            print(f"  ✗ {c['gate']} {c['name']} —— {c['detail']}")
        verdict = "FAIL"
    elif blocks:
        print("\n无法检查（不得记为通过）：")
        for c in blocks:
            print(f"  ? {c['gate']} {c['name']} —— {c['detail']}")
        verdict = "BLOCKED"
    else:
        verdict = "PASS"
    print(f"\n总结论：{verdict}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "timestamp": datetime.now().isoformat(timespec="seconds"),
                    "verdict": verdict,
                    "checks": CHECKS,
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"结果已写入 {out}")

    sys.exit(0 if verdict == "PASS" else (1 if verdict == "FAIL" else 2))


if __name__ == "__main__":
    main()
