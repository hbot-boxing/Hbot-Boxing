"""Original sandbag reward functions with named MuJoCo state selections."""

import torch

from holoboxing.training.envs.entities import SceneEntityCfg
from holoboxing.training.tasks.combat.mdp import rewards
from holoboxing.training.tasks.combat.config.sandbag import (
    BODY_NAMES,
    JOINT_NAMES,
)


def entity(name, bodies=None):
    return SceneEntityCfg(
        name,
        body_names=bodies,
        body_ids=[BODY_NAMES.index(n) for n in bodies]
        if bodies
        else slice(None),
    )


def joint_limits(env, asset_cfg):
    data = env.scene[asset_cfg.name].data
    q, limits = data.joint_pos, data.soft_joint_pos_limits
    return (
        (limits[..., 0] - q).clamp_min(0) + (q - limits[..., 1]).clamp_min(0)
    ).sum(-1)


def terminate_reward(env, asset_cfg, minimum_height):
    return rewards.terminate_reward(
        env,
        asset_cfg=asset_cfg,
        minimum_height=env.physics.floor_height + minimum_height,
    )


def _torso_distance(env, asset_cfg):
    """双方躯干原点的水平间距（米）。"""
    ego = env.scene[asset_cfg.name]
    opp = env.get_opponent(asset_cfg.name)
    delta = (
        ego.data.body_pos_w[:, ego.body_names.index("torso_link")]
        - opp.data.body_pos_w[:, opp.body_names.index("torso_link")]
    )
    return torch.norm(delta[:, :2], dim=-1)


def impulse_hit_reward(
    env,
    asset_cfg,
    threshold_ns=5.0,
    vel_threshold=1.0,
    max_ratio=1.5,
):
    """B 侧冲量稠密项：接触力 × 步长 ≈ 冲量，按官方 5.0 N·s 门槛归一化。

    与 `offensive_hit_reward_punch`（过阈值才给 1.0）不同，这一项在阈值以下
    也按比例给梯度，专门治"信号太稀疏"。
    """
    agent = asset_cfg.name
    force = env.scene.sensors[f"contact_sensor_{agent}_torso"].data.force_matrix_w
    impulse = force[:, 0].norm(dim=-1).sum(dim=-1) * float(env.step_dt)
    ego = env.scene[agent]
    speed = torch.stack(
        [
            ego.data.body_lin_vel_w[:, ego.body_names.index(name)].norm(dim=-1)
            for name in ("left_wrist_yaw_link", "right_wrist_yaw_link")
        ],
        dim=-1,
    ).max(dim=-1).values
    return (impulse / threshold_ns).clamp(0.0, max_ratio) * (speed > vel_threshold).float()


def engagement_reward(env, asset_cfg, stand_off_m=1.05, sigma_m=0.30):
    """B 侧距离带：躯干间距的高斯势，峰在 stand_off_m，处处有梯度。"""
    distance = _torso_distance(env, asset_cfg)
    return torch.exp(-((distance - stand_off_m) ** 2) / (2.0 * sigma_m ** 2))


def clinch_penalty(env, asset_cfg, near_m=0.9, rate=1.0, cap_s=2.5):
    """B 侧贴脸惩罚：间距 < near_m 时按已停留秒数线性加重，离开即清零。"""
    distance = _torso_distance(env, asset_cfg)
    dt = float(env.step_dt)
    state = getattr(env, "_b_clinch_s", None)
    if state is None or state.shape != distance.shape:
        state = torch.zeros_like(distance)
    state = torch.where(distance < near_m, state + dt, torch.zeros_like(state))
    env._b_clinch_s = state
    return -rate * state.clamp(max=cap_s) * dt


def terms(agent):
    own = entity(agent)
    other = "robot_B" if agent == "robot_A" else "robot_A"
    sensor = entity("contact_sensor_" + agent)
    opponent = entity("contact_sensor_" + other)
    if agent == "robot_B":
        return [
            (
                "stand_still",
                1.0,
                rewards.stand_still_reward,
                dict(asset_cfg=own),
            ),
            (
                "balance",
                1.0,
                rewards.balance_reward,
                dict(asset_cfg=own, upright_threshold=0.7, with_angular=True),
            ),
        ]
    return [
        (
            "action_rate_l2",
            -0.05,
            rewards.custom_action_rate_l2,
            dict(asset_cfg=own),
        ),
        (
            "foot_slip_penalty",
            -0.05,
            rewards.foot_slip_penalty,
            dict(
                asset_cfg=own,
                sensor_cfg=entity(
                    sensor.name,
                    ["left_ankle_roll_link", "right_ankle_roll_link"],
                ),
                threshold=0.1,
            ),
        ),
        ("joint_limit", -2.0, joint_limits, dict(asset_cfg=own)),
        (
            "facing_reward",
            0.8,
            rewards.facing_reward,
            dict(asset_cfg=own, target_body_name="torso_link", sigma=0.5),
        ),
        (
            "vel_reward",
            0.5,
            rewards.vel_reward,
            dict(
                asset_cfg=own,
                target_body_name="torso_link",
                sigma=0.25,
                tar_speed=1.0,
            ),
        ),
        (
            "strike_reward",
            0.3,
            rewards.strike_reward,
            dict(
                asset_cfg=own,
                sensor_cfg_ego=entity(sensor.name, ["torso_link"]),
                sensor_cfg_opponent=entity(opponent.name, ["torso_link"]),
                target_body_weights=[1.0],
            ),
        ),
        (
            "active_hit_shaping_reward",
            1.5,
            rewards.active_hit_shaping_reward,
            dict(
                asset_cfg=own,
                hit_body_names=["left_wrist_yaw_link", "right_wrist_yaw_link"],
                target_body_names=["torso_link"],
                sigma=1.0,
                vel_threshold=0.8,
                gate_temperature=10.0,
            ),
        ),
        (
            "engagement_reward",
            1.2,
            engagement_reward,
            dict(asset_cfg=own, stand_off_m=0.85, sigma_m=0.25),
        ),
        (
            "terminate_reward",
            0.3,
            terminate_reward,
            dict(asset_cfg=own, minimum_height=0.4),
        ),
        (
            "energy_saving_penalty",
            -1e-5,
            rewards.energy_saving_penalty,
            dict(
                asset_cfg=own,
                distance_threshold=0.75,
                std=0.5,
                joint_names=[
                    n
                    for n in JOINT_NAMES
                    if any(
                        part in n
                        for part in ("waist", "shoulder", "elbow", "wrist")
                    )
                ],
            ),
        ),
        (
            "offensive_hit_reward_punch",
            50.0,
            rewards.offensive_hit_reward_punch,
            dict(
                asset_cfg=own,
                sensor_cfg1=entity(
                    sensor.name,
                    ["left_wrist_yaw_link", "right_wrist_yaw_link"],
                ),
                sensor_cfg2=entity(opponent.name, ["torso_link"]),
                threshold=1.0,
                vel_threshold=1.0,
                relative_by_ego=True,
            ),
        ),
        (
            "impulse_hit_reward",
            40.0,
            impulse_hit_reward,
            dict(
                asset_cfg=own,
                threshold_ns=5.0,
                vel_threshold=1.0,
                max_ratio=1.5,
            ),
        ),
        (
            "defensive_hit_penalty_punch",
            -8.0,
            rewards.defensive_hit_penalty_punch,
            dict(
                asset_cfg=own,
                sensor_cfg1=entity(
                    opponent.name,
                    [
                        "left_ankle_roll_link",
                        "right_ankle_roll_link",
                        "left_wrist_yaw_link",
                        "right_wrist_yaw_link",
                    ],
                ),
                sensor_cfg2=entity(
                    sensor.name,
                    [
                        "right_hip_roll_link",
                        "left_hip_roll_link",
                        "torso_link",
                    ],
                ),
                threshold=1.0,
                vel_threshold=1.0,
                relative_by_ego=True,
            ),
        ),
        (
            "clinch_penalty",
            1.0,
            clinch_penalty,
            dict(asset_cfg=own, near_m=0.55, rate=1.0, cap_s=2.5),
        ),
        (
            "complete_punch_reward",
            0.05,
            rewards.complete_punch_reward,
            dict(
                asset_cfg=own,
                max_steps=40,
                v_start_thresh=0.75,
                retract_ratio=0.3,
                dist_rescale=True,
                max_dist=1.0,
                min_dist=0.5,
                scale=0.05,
                penalty_shift=1.0,
            ),
        ),
    ]
