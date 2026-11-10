#!/usr/bin/env python3
"""13.2: generate synthetic forward-walk source motions for gait BC.

Output schema is the single-role `g1_breadth_first_motion_npz_v1` path read by
`holoboxing.data.records.load_trajectory`:
    joint_names (29,)
    joint_pos  (N, 29)
    body_pos_w (N, 1, 3)   # pelvis world position (note explicit role axis)
    body_quat_w(N, 1, 4)   # pelvis wxyz
    fps        ()          # scalar

Neutral standing pose (pelvis height, base joint angles) is taken from
assets/initial-state.json so the reference stays physically plausible; a
sinusoidal leg swing is added on top and the pelvis is translated forward
toward the opponent.
"""

import json
from pathlib import Path

import numpy as np

INIT = Path("/mnt/hbotdata/tmp/HoloMotion/holoboxing/assets/initial-state.json")


def build(side, speed, seconds, step_hz, hip_amp, knee_amp, fps=50):
    state = json.loads(INIT.read_text())
    dof = list(state["dof_names"])
    qpos = np.asarray(state["qpos"][side], np.float64)  # [pos3, quat4, joints29]
    root0, quat0, base = qpos[:3].copy(), qpos[3:7].copy(), qpos[7:].copy()
    idx = {name: i for i, name in enumerate(dof)}

    n = int(round(fps * seconds))
    t = np.arange(n) / fps
    phase = 2.0 * np.pi * step_hz * t
    s = np.sin(phase)

    q = np.tile(base, (n, 1))
    l_hip, r_hip = idx["left_hip_pitch_joint"], idx["right_hip_pitch_joint"]
    l_kne, r_kne = idx["left_knee_joint"], idx["right_knee_joint"]
    l_ank, r_ank = idx["left_ankle_pitch_joint"], idx["right_ankle_pitch_joint"]

    q[:, l_hip] = base[l_hip] + hip_amp * s
    q[:, r_hip] = base[r_hip] - hip_amp * s
    q[:, l_kne] = base[l_kne] + knee_amp * np.clip(s, 0.0, None)
    q[:, r_kne] = base[r_kne] + knee_amp * np.clip(-s, 0.0, None)
    q[:, l_ank] = base[l_ank] - 0.4 * hip_amp * s
    q[:, r_ank] = base[r_ank] + 0.4 * hip_amp * s

    # red starts at x=-1 (side 0) and walks +x toward blue at x=+1, and vice versa
    direction = 1.0 if side == 0 else -1.0
    root = np.tile(root0, (n, 1))
    root[:, 0] = root0[0] + direction * speed * t
    quat = np.tile(quat0 / np.linalg.norm(quat0), (n, 1))

    return {
        "joint_names": np.asarray(dof),
        "joint_pos": q.astype(np.float64),
        "body_pos_w": root[:, None, :].astype(np.float64),
        "body_quat_w": quat[:, None, :].astype(np.float64),
        "fps": np.asarray([fps], np.int64),
    }


def main():
    out = Path("/mnt/hbotdata/tmp/synthetic_walk_src_v4")
    out.mkdir(parents=True, exist_ok=True)
    # speed = 步频 × FK 实测踝 x 跨度；6 档全部 ≤0.78 m/s（冻结底层控制器跟踪上限约 0.75），
    # 分布前移：4/6 落在 0.71~0.77，逼策略走快
    specs = [
        # name, side, speed(m/s), seconds, step_hz, hip_amp, knee_amp
        ("walk_046", 0, 0.46, 2.5, 0.95, 0.30, 0.40),
        ("walk_064", 0, 0.64, 2.5, 1.15, 0.35, 0.43),
        ("walk_071", 0, 0.71, 2.5, 1.25, 0.36, 0.44),
        ("walk_074", 0, 0.74, 2.5, 1.55, 0.29, 0.39),
        ("walk_074q", 0, 0.74, 2.5, 1.70, 0.26, 0.36),
        ("walk_077", 0, 0.77, 2.5, 1.30, 0.38, 0.45),
    ]
    for name, side, speed, sec, hz, ha, ka in specs:
        data = build(side, speed, sec, hz, ha, ka)
        path = out / f"{name}.npz"
        np.savez(path, **data)
        x0 = float(data["body_pos_w"][0, 0, 0])
        x1 = float(data["body_pos_w"][-1, 0, 0])
        print(
            f"wrote {path} frames={len(data['joint_pos'])} "
            f"root_x {x0:.3f} -> {x1:.3f} travel={abs(x1 - x0):.2f}m "
            f"({abs(x1 - x0) / (len(data['joint_pos']) - 1) / 0.02:.4f} m/frame)"
        )


if __name__ == "__main__":
    main()
