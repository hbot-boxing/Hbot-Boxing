#!/usr/bin/env python3
"""1097 观测 / 225 动作的左右镜像（世界 y 轴，M = diag(1, -1, 1)）。

规则来源：docs/阶段文档/训练改动清单与预期检验-20261106.md §115，
以及当时逐关节核对过的 /tmp/probe_mirror_axis.py（mujoco FK 实测 PASS）。

点位顺序固定为官方 input_link_names（见 holoboxing/evaluation/runtime/model_contract.py）：
    0 pelvis, 1 left_wrist_yaw_link, 2 right_wrist_yaw_link,
    3 left_ankle_roll_link, 4 right_ankle_roll_link

各切片含义（见 holoboxing/training/tasks/combat/mdp/geometry.py raw_self / reframe_c）：
    obs[0:1080]  10 帧 × 108：每帧 [0:3] 骨盆角速度(机体系)、[3:48] 5 点当前位姿(9)、
                 [48:63] 5 点线速度(3)、[63:108] 5 点上一帧位姿(9)
    obs[1080:1095] 对方 5 点位置（本方骨盆系）
    obs[1095:1097] 剩余时间 / 净胜分（镜像不改变；训练侧恒为 0）
    action[0:225] 5 帧 × 5 点 × 9（骨盆系目标位姿）

用法：
    $HB_PY -c "from tools.mirror_obs_action import mirror_obs, mirror_action"
    $HB_PY tools/mirror_obs_action.py        # 跑自检
"""

import torch

POINT_SWAP = (0, 2, 1, 4, 3)
FRAMES = 10
FRAME_DIM = 108
HISTORY_DIM = FRAMES * FRAME_DIM
TASK_DIM = 15
OBS_DIM = 1097
ACTION_DIM = 225


def _rows(shape):
    total = 1
    for size in shape:
        total *= size
    return total


def _flip_y(values):
    out = values.clone()
    out[..., 1] = -out[..., 1]
    return out


def _mirror_pose9(values):
    """(..., 5, 9) -> 点位 1<->2 / 3<->4 互换，位置与 rot_xz 两列分别 (x,-y,z)。"""
    out = values[..., POINT_SWAP, :].clone()
    out[..., 0:3] = _flip_y(out[..., 0:3])
    out[..., 3:6] = _flip_y(out[..., 3:6])
    out[..., 6:9] = _flip_y(out[..., 6:9])
    return out


def mirror_vec3(values):
    """(..., 5, 3) -> 点位互换 + y 取负（对方 5 点位置就是这一格式）。"""
    return _flip_y(values[..., POINT_SWAP, :])


def _mirror_omega(values):
    """角速度伪矢量：ω' = (-ωx, ωy, -ωz)。"""
    out = values.clone()
    out[..., 0] = -out[..., 0]
    out[..., 2] = -out[..., 2]
    return out


def mirror_obs(obs):
    """任意前置维 + 末维 1097 的观测镜像（不改原张量）。"""
    if obs.shape[-1] != OBS_DIM:
        raise ValueError("obs 最后一维必须是 1097")
    out = obs.clone()
    shape = obs.shape
    rows = _rows(shape[:-1])

    h = obs[..., :HISTORY_DIM].reshape(rows, FRAMES, FRAME_DIM).clone()
    h[..., 0:3] = _mirror_omega(h[..., 0:3])
    h[..., 3:48] = _mirror_pose9(h[..., 3:48].reshape(rows, FRAMES, 5, 9)).reshape(
        rows, FRAMES, 45
    )
    h[..., 48:63] = mirror_vec3(
        h[..., 48:63].reshape(rows, FRAMES, 5, 3)
    ).reshape(rows, FRAMES, 15)
    h[..., 63:108] = _mirror_pose9(
        h[..., 63:108].reshape(rows, FRAMES, 5, 9)
    ).reshape(rows, FRAMES, 45)
    out[..., :HISTORY_DIM] = h.reshape(*shape[:-1], HISTORY_DIM)

    task = obs[..., HISTORY_DIM : HISTORY_DIM + TASK_DIM].reshape(rows, 5, 3)
    out[..., HISTORY_DIM : HISTORY_DIM + TASK_DIM] = mirror_vec3(task).reshape(
        *shape[:-1], TASK_DIM
    )
    # obs[..., 1095:1097] 保持不变
    return out


def mirror_action(action):
    """任意前置维 + 末维 225 的动作镜像（5 帧 × 5 点 × 9，骨盆系目标位姿）。"""
    if action.shape[-1] != ACTION_DIM:
        raise ValueError("action 最后一维必须是 225")
    shape = action.shape
    rows = _rows(shape[:-1])
    values = action.reshape(rows, 5, 5, 9)
    return _mirror_pose9(values).reshape(shape)


def _self_test():
    torch.manual_seed(0)
    obs = torch.zeros(3, OBS_DIM)
    obs[..., :HISTORY_DIM] = torch.randn(3, HISTORY_DIM)
    obs[..., HISTORY_DIM : HISTORY_DIM + TASK_DIM] = torch.randn(3, TASK_DIM)
    obs[..., HISTORY_DIM + TASK_DIM :] = 0.0
    action = torch.randn(3, ACTION_DIM)
    ok = True

    back_obs = mirror_obs(mirror_obs(obs))
    err_obs = float((back_obs - obs).abs().max())
    back_act = mirror_action(mirror_action(action))
    err_act = float((back_act - action).abs().max())
    ok &= err_obs == 0.0 and err_act == 0.0
    print("对合性   obs 最大误差 %.1e / action 最大误差 %.1e" % (err_obs, err_act))

    # 解码级校验：decode_output(M p, M R M, mirror(action)) == M · decode_output(p, R, action)
    # 四元数镜像解析式：q' = [w, -x, y, -z]（等价于 Rot(M a, -θ)，与 ω 的伪矢量规则同源）。
    from holoboxing.training.tasks.combat.mdp.geometry import decode_output

    flip = torch.diag(torch.tensor([1.0, -1.0, 1.0]))
    p = torch.tensor(
        [[[0.3, 0.4, 0.75], [0.2, 0.54, 1.1], [0.2, -0.54, 1.1], [0.0, 0.15, 0.1], [0.0, -0.15, 0.1]]]
    )
    q = torch.tensor([[0.9239, 0.0, 0.0, 0.3827]]).repeat(1, 5, 1)
    p2 = (flip @ p.transpose(-1, -2)).transpose(-1, -2)
    q2 = (q * torch.tensor([1.0, -1.0, 1.0, -1.0])).repeat(1, 1, 1)
    positions, rotations = decode_output(p, q, action[:1])
    positions2, rotations2 = decode_output(p2, q2, mirror_action(action[:1]))
    expect_p = (flip @ positions[..., POINT_SWAP, :].transpose(-1, -2)).transpose(-1, -2)
    expect_r = flip @ rotations[..., POINT_SWAP, :, :] @ flip
    err_p = float((positions2 - expect_p).abs().max())
    err_r = float((rotations2 - expect_r).abs().max())
    ok &= err_p < 1e-4 and err_r < 1e-4
    print("解码级   位置最大误差 %.1e / 朝向最大误差 %.1e" % (err_p, err_r))

    print("结论：" + ("PASS" if ok else "FAIL"))
    return ok


if __name__ == "__main__":
    raise SystemExit(0 if _self_test() else 1)
