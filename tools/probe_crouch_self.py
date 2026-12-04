#!/usr/bin/env python3
"""EXP-27 自身静蹲可行性探针（只读：不改训练配置、不改官方代码）。

问题：对局回放实测强对手骨盆高度中位 0.65~0.66 m，我们的产物 0.73~0.76 m。
本探针回答「现有上层策略 + 冻结下控，能不能稳定蹲到 0.60~0.65 m 且还能出拳」。

做法：不改策略权重，只在闭环里给策略输出的「骨盆目标点」叠加比例高度控制器：
    dz = clip(KP * (target_h - h_pelvis), -0.20, +0.03)
    a[:, :, 0, 2] += dz        # 5 个未来帧的骨盆点 z
踝点不动（脚仍贴地），所以这等价于屈膝下蹲。

用法：
    source scripts/train_env.sh && $HB_PY tools/probe_crouch_self.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from check_route_01_02 import (  # noqa: E402
    ACTION_DIM,
    _setup_import_paths,
    build_env,
    load_policy,
    setup_scene,
)

EGO_ONNX = "/mnt/hbotdata/tmp/probe_crouch/rl300y.onnx"
OPP_ONNX = "/mnt/hbotdata/tmp/boxing-sl-full200/sl_c.onnx"
TARGETS = (0.75, 0.70, 0.65, 0.60)
WARM = 40
STEPS = 600
KP = 1.5
DZ_MIN, DZ_MAX = -0.20, 0.03
DT = 0.02
OUTDIR = ROOT / "outputs/probe_crouch_self"


def policy_out(sess, name, obs_ego):
    x = obs_ego.detach().cpu().numpy().astype(np.float32)
    return sess.run(None, {name: x})[0].reshape(1, 5, 5, 9).copy()


def body_ids(env):
    host = env.physics.host
    names = (
        "p1_pelvis",
        "p1_left_wrist_yaw_link",
        "p1_right_wrist_yaw_link",
        "p2_pelvis",
        "p2_torso_link",
    )
    return {n: host.body(n).id for n in names}


def positions(env):
    import warp as wp

    arr = wp.to_torch(env.physics.data.xpos)
    arr = arr[0] if arr.ndim == 3 else arr
    return arr.detach().cpu().numpy()


def run_one(env, ids, ego, opp, target_h):
    setup_scene(env, opp_xy=(1.2, 0.0), warmup=0)
    obs, _, _, _ = env.step(
        {
            "robot_A": torch.zeros(1, ACTION_DIM, device=env.device),
            "robot_B": torch.zeros(1, ACTION_DIM, device=env.device),
        }
    )
    for _ in range(WARM):
        a = policy_out(ego[0], ego[1], obs["robot_A"]["task_policy"])
        b = policy_out(opp[0], opp[1], obs["robot_B"]["task_policy"])
        obs, _, _, _ = env.step(
            {
                "robot_A": torch.as_tensor(a.reshape(1, 225), device=env.device),
                "robot_B": torch.as_tensor(b.reshape(1, 225), device=env.device),
            }
        )

    rec = {
        "pelvis_z": [],
        "glove_z": [],
        "glove_speed": [],
        "gap": [],
        "dz": [],
        "fallen": 0,
    }
    prev_w = None
    for _ in range(STEPS):
        p = positions(env)
        h = float(p[ids["p1_pelvis"], 2])
        dz = float(np.clip(KP * (target_h - h), DZ_MIN, DZ_MAX))
        a = policy_out(ego[0], ego[1], obs["robot_A"]["task_policy"])
        a[:, :, 0, 2] += dz
        # 踝点、双腕点同步反向补偿：保持世界高度不变，只降骨盆 → 真正的屈膝下蹲。
        # 只压骨盆点而不补偿踝点，等于把整条腿往地里压，下控会顶住（第一版探针已验证饱和）。
        a[:, :, 3:5, 2] -= dz
        a[:, :, 1:3, 2] -= dz
        b = policy_out(opp[0], opp[1], obs["robot_B"]["task_policy"])
        obs, _, _, _ = env.step(
            {
                "robot_A": torch.as_tensor(a.reshape(1, 225), device=env.device),
                "robot_B": torch.as_tensor(b.reshape(1, 225), device=env.device),
            }
        )
        p = positions(env)
        w = p[[ids["p1_left_wrist_yaw_link"], ids["p1_right_wrist_yaw_link"]]]
        torso = p[ids["p2_torso_link"]]
        rec["pelvis_z"].append(float(p[ids["p1_pelvis"], 2]))
        rec["glove_z"].append(float(w[:, 2].mean()))
        rec["dz"].append(dz)
        rec["gap"].append(float(np.linalg.norm(w - torso, axis=1).min()))
        if prev_w is not None:
            rec["glove_speed"].append(float(np.linalg.norm(w - prev_w, axis=1).max() / DT))
        prev_w = w
        if bool(env.metrics["robot_A"]["fallen"].any()):
            rec["fallen"] += 1

    tail = slice(-300, None)
    pz = np.asarray(rec["pelvis_z"])[tail]
    gz = np.asarray(rec["glove_z"])[tail]
    gs = np.asarray(rec["glove_speed"])
    gap = np.asarray(rec["gap"])
    return {
        "target_h": target_h,
        "pelvis_mean": float(pz.mean()),
        "pelvis_std": float(pz.std()),
        "pelvis_min": float(np.asarray(rec["pelvis_z"]).min()),
        "glove_z_mean": float(gz.mean()),
        "glove_speed_p95": float(np.percentile(gs, 95)),
        "glove_speed_max": float(gs.max()),
        "gap_min": float(gap.min()),
        "gap_median": float(np.median(gap)),
        "near_frames": int((gap < 0.12).sum()),
        "dz_mean": float(np.asarray(rec["dz"]).mean()),
        "fallen_frames": rec["fallen"],
    }


def main():
    _setup_import_paths()
    env = build_env()
    ids = body_ids(env)
    ego = load_policy(EGO_ONNX, use_cuda=True)
    opp = load_policy(OPP_ONNX, use_cuda=True)
    rows = []
    for target in TARGETS:
        r = run_one(env, ids, ego, opp, target)
        rows.append(r)
        print(
            "  目标 %.2f → 骨盆 %.3f±%.3f (min %.3f)  手套高 %.3f  朝敌峰值速 %.2f m/s  "
            "最近间距 %.2f  贴身帧 %d  倒地帧 %d  dz %.3f"
            % (
                r["target_h"], r["pelvis_mean"], r["pelvis_std"], r["pelvis_min"],
                r["glove_z_mean"], r["glove_speed_p95"], r["gap_min"],
                r["near_frames"], r["fallen_frames"], r["dz_mean"],
            )
        )
    OUTDIR.mkdir(parents=True, exist_ok=True)
    (OUTDIR / "probe.json").write_text(json.dumps(rows, indent=2))
    print(f"\n已写入 {OUTDIR / 'probe.json'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
