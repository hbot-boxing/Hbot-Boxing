#!/usr/bin/env python3
"""03 阶段前置验证（v2）：从同一物理状态分叉，测下控能否"出拳"。

v1 的问题：对照组与实验组各自从 reset 跑 600 步，落点相差 1.3 m，无法比较。
v2 改为跑到对手附近后保存 qpos/qvel 快照，两组从同一状态分叉。

指标改成相对量，避免被整体位移污染：
  1. 手腕相对骨盆的最大位移（偏移是否真的让手伸出去）
  2. 手腕峰值相对速度
  3. 骨盆最低高度
  4. 手到对手的最小距离（30 步内）

用法：
    source scripts/train_env.sh && $HB_PY tools/probe_punch_feasibility.py
"""

import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from check_route_01_02 import (  # noqa: E402
    build_env,
    load_policy,
    setup_scene,
    _setup_import_paths,
)

ONNX = "/mnt/hbotdata/tmp/sl_walk_v4_800ep/sl_walk_v4.onnx"
DT = 0.02
APPROACH_STEPS = 300
PUNCH_STEPS = 30
PUNCH_DX = 0.30
OPP_XY = (1.0, 0.0)
STATE_KEYS = (
    "qpos", "qvel", "qacc", "qacc_warmstart",
    "ctrl", "qfrc_applied", "xfrc_applied", "act",
)

# body 索引：0=world，A 为 1..38，B 为 39..76
A_PELVIS, A_LWRIST, A_RWRIST = 1, 27, 35
B_PELVIS = 39


def body_pos(env):
    import warp as wp

    arr = wp.to_torch(env.physics.data.xpos).cpu().numpy()
    return arr[0] if arr.ndim == 3 else arr


def snapshot(env):
    import warp as wp

    d = env.physics.data
    snap = {}
    for k in STATE_KEYS:
        arr = getattr(d, k, None)
        if arr is not None:
            snap[k] = wp.to_torch(arr).clone()
    snap["__time"] = float(wp.to_torch(d.time).flatten()[0].item())
    snap["__measured"] = {
        k: v.clone() for k, v in env.measured.items()
    } if isinstance(env.measured, dict) else env.measured.clone()
    snap["__prev"] = {a: env.action_managers[a].prev_action.clone() for a in env.action_managers}
    snap["__action"] = {a: env.action_managers[a].action.clone() for a in env.action_managers}
    return snap


def restore(env, snap):
    import warp as wp

    d = env.physics.data
    for k, v in snap.items():
        if k.startswith("__"):
            continue
        wp.to_torch(getattr(d, k)).copy_(v)
    wp.to_torch(d.time).fill_(snap["__time"])
    # xpos 等派生量必须重算，否则读数还是上一次 rollout 的旧值
    env.physics.forward()
    if isinstance(env.measured, dict):
        for k, v in snap["__measured"].items():
            env.measured[k].copy_(v)
    else:
        env.measured.copy_(snap["__measured"])
    for a, v in snap["__prev"].items():
        env.action_managers[a].prev_action.copy_(v)
    for a, v in snap["__action"].items():
        env.action_managers[a].action.copy_(v)
    env._state()
    return env._read(torch.zeros(1, dtype=torch.bool, device=env.device))


def policy_action(sess, name, obs):
    x = obs["robot_A"]["task_policy"].detach().cpu().numpy().astype(np.float32)
    return sess.run(None, {name: x})[0]


def rollout(env, obs, sess, name, punch):
    """从给定状态跑 PUNCH_STEPS 步，返回相对量指标。"""
    p0 = body_pos(env)
    pelvis0 = p0[A_PELVIS].copy()
    rel0 = {"L": p0[A_LWRIST] - pelvis0, "R": p0[A_RWRIST] - pelvis0}
    lw_rel, rw_rel, pelvis_z, gap = [], [], [], []

    for _ in range(PUNCH_STEPS):
        act = policy_action(sess, name, obs)
        a = act.reshape(1, 5, 5, 9).copy()
        if punch:
            a[:, 1, :, 0] += PUNCH_DX
            a[:, 2, :, 0] += PUNCH_DX
        obs, _, _, _ = env.step({
            "robot_A": torch.as_tensor(a.reshape(1, 225), device=env.device),
            "robot_B": torch.zeros(1, 225, device=env.device),
        })
        p = body_pos(env)
        pelvis = p[A_PELVIS]
        lw_rel.append(p[A_LWRIST] - pelvis)
        rw_rel.append(p[A_RWRIST] - pelvis)
        pelvis_z.append(float(pelvis[2]))
        gap.append(float(min(
            np.linalg.norm(p[A_LWRIST] - p[B_PELVIS]),
            np.linalg.norm(p[A_RWRIST] - p[B_PELVIS]),
        )))

    lw_rel = np.asarray(lw_rel)
    rw_rel = np.asarray(rw_rel)
    travel = float(max(
        np.linalg.norm(lw_rel - rel0["L"], axis=1).max(),
        np.linalg.norm(rw_rel - rel0["R"], axis=1).max(),
    ))
    peak = float(max(
        np.abs(np.diff(lw_rel, axis=0)).max() / DT,
        np.abs(np.diff(rw_rel, axis=0)).max() / DT,
    ))
    return {
        "start_gap": float(min(
            np.linalg.norm(p0[A_LWRIST] - p0[B_PELVIS]),
            np.linalg.norm(p0[A_RWRIST] - p0[B_PELVIS]),
        )),
        "rel_travel": travel,
        "rel_peak_v": peak,
        "pelvis_min_z": min(pelvis_z),
        "hand_min_gap": min(gap),
    }


def main():
    _setup_import_paths()
    env = build_env()
    sess, name, _ = load_policy(ONNX, use_cuda=True)

    setup_scene(env, opp_xy=OPP_XY, warmup=10)
    obs = None
    for _ in range(APPROACH_STEPS):
        act = policy_action(sess, name, obs) if obs is not None else np.zeros((1, 225), np.float32)
        obs, _, _, _ = env.step({
            "robot_A": torch.as_tensor(act, device=env.device),
            "robot_B": torch.zeros(1, 225, device=env.device),
        })
    print(f"\n[接近] {APPROACH_STEPS} 步后已到对手附近，开始快照分叉")

    snap = snapshot(env)
    obs_ref = obs

    print(f"\n[对照] 纯策略 {PUNCH_STEPS} 步")
    base = rollout(env, obs_ref, sess, name, punch=False)
    for k, v in base.items():
        print(f"    {k:14s} {v:.3f}")

    obs2 = restore(env, snap)
    print(f"\n[实验] 策略 + 左右腕 x{PUNCH_DX:+.2f}m，{PUNCH_STEPS} 步")
    test = rollout(env, obs2, sess, name, punch=True)
    for k, v in test.items():
        print(f"    {k:14s} {v:.3f}")

    drift = abs(test["start_gap"] - base["start_gap"])
    print(f"\n[分叉校验] 两组起始手-对手距离差 {drift:.4f} m（<0.02 才算恢复成功）")

    print("\n[判定]")
    checks = [
        ("手腕相对位移增量 ≥ 0.10 m",
         test["rel_travel"] - base["rel_travel"] >= 0.10,
         f"{test['rel_travel'] - base['rel_travel']:+.3f}"),
        ("手腕相对峰值速度 ≥ 1.0 m/s", test["rel_peak_v"] >= 1.0, f"{test['rel_peak_v']:.3f}"),
        ("骨盆最低 ≥ 0.60 m", test["pelvis_min_z"] >= 0.60, f"{test['pelvis_min_z']:.3f}"),
        ("手到对手 ≤ 0.25 m", test["hand_min_gap"] <= 0.25, f"{test['hand_min_gap']:.3f}"),
    ]
    ok_all = drift < 0.02
    for label, ok, val in checks:
        print(f"    {'PASS' if ok else 'FAIL'}  {label:26s} 实测 {val}")
        ok_all = ok_all and ok
    if drift >= 0.02:
        print("    BLOCKED  分叉恢复不成功，以上判定无效")
    print(f"\n总判定：{'PASS' if ok_all else 'FAIL'}")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
