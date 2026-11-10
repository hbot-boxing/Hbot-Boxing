#!/usr/bin/env python3
"""实测动作 9 维前三个分量在世界上对应哪个方向。

对 left_wrist_yaw_link 分别给 x/y/z 分量 +0.3，跑 6 步，读腕部世界位移。
输出 Δ(dx, dy, dz)，据此确定"前伸"该加哪个分量。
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
WRIST = "left_wrist_yaw_link"
DX = 0.30
STEPS = 6


def xpos(env):
    import warp as wp

    arr = wp.to_torch(env.physics.data.xpos).cpu().numpy()
    return arr[0] if arr.ndim == 3 else arr


def wrist_idx(env):
    local = env.scene["robot_A"].body_names.index(WRIST)
    return int(env.physics.body_ids[0, local])


def main():
    _setup_import_paths()
    env = build_env()
    sess, name, _ = load_policy(ONNX, use_cuda=True)
    setup_scene(env, opp_xy=(1.0, 0.0), warmup=10)
    idx = wrist_idx(env)
    print(f"left_wrist body id = {idx}")

    def step_act(action):
        obs, _, _, _ = env.step({
            "robot_A": torch.as_tensor(action, device=env.device),
            "robot_B": torch.zeros(1, 225, device=env.device),
        })
        return obs

    # 先跑 20 步让姿态稳定，同时拿到策略基准动作
    obs = None
    base = None
    for _ in range(20):
        if obs is None:
            a0 = np.zeros((1, 225), np.float32)
        else:
            a0 = sess.run(None, {
                name: obs["robot_A"]["task_policy"].detach().cpu().numpy().astype(np.float32)
            })[0]
        base = a0.copy()
        obs = step_act(a0)

    for comp in range(3):
        start = xpos(env)[idx].copy()
        a = base.reshape(1, 5, 5, 9).copy()
        a[:, :, 1, comp] += DX
        for _ in range(STEPS):
            step_act(a.reshape(1, 225).astype(np.float32))
        d = xpos(env)[idx] - start
        print(f"comp={comp}  Δworld = ({d[0]:+.3f}, {d[1]:+.3f}, {d[2]:+.3f})  |Δ|={np.linalg.norm(d):.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
