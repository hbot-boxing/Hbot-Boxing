"""03 阶段脚本专家：在策略输出上「整体替换」手腕目标三分量来实现出拳。

动作语义（2026-11-09 实测确认，非推断）：
    action.reshape(5, 5, 9) = (未来帧, 目标点, 9 维)
    目标点 0=pelvis  1=左腕  2=右腕  3=左踝  4=右踝
    9 维的前三分量 = (前后, 侧向, 竖直)，单位 m，相对骨盆且随根朝向旋转

实测依据（/tmp/probe_hand_height.py 输出）：
    策略自身给出的左腕目标 ≈ (前后 +0.015, 侧向 +0.653, 竖直 +0.553)
    即双手向两侧张开 65 cm、抬高 55 cm 的抱架姿态。
    只加大「前后」分量（0.5 m）实测净位移仅 4 cm —— IK 会把单维偏移分摊掉，
    必须三分量一起换，手才会伸到身前。

本模块只做纯计算，不依赖仿真环境，方便单独测试与复用。
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ACTION_DIM = 225
SLOT_PELVIS = 0
SLOT_LEFT_WRIST = 1
SLOT_RIGHT_WRIST = 2


@dataclass
class ExpertConfig:
    """专家参数。默认值来自实测姿态与拳击常识，需回放确认后再调。"""

    punch_range: float = 0.75      # 距对手小于此值才出拳（m）
    punch_angle: float = 0.7       # 方位角偏差小于此值才出拳（rad，约 40°）
    fwd: float = 0.45              # 出拳时手腕目标的前后分量（m）
    lat: float = 0.10              # 出拳时手腕目标的侧向分量绝对值（m）
    up: float = 0.25               # 出拳时手腕目标的竖直分量（m）
    punch_period: int = 12         # 每 N 步切换一次手臂（交替出拳）
    reach_gain: float = 0.10       # 距离仍远时对骨盆前后分量的推进量（m）


# 左右腕的侧向符号：左腕在 +y 还是 -y 需由自检确认，先按镜像对称写
LAT_SIGN = {SLOT_LEFT_WRIST: +1.0, SLOT_RIGHT_WRIST: -1.0}


def expert_action(
    base: np.ndarray,
    opp_fwd: float,
    opp_lat: float,
    step: int,
    cfg: ExpertConfig | None = None,
) -> tuple[np.ndarray, dict]:
    """生成专家动作。

    Args:
        base: 策略输出，形状 (225,)，作为「行走姿态」底座保留
        opp_fwd: 对手在自身根朝向系下的前后坐标（m，正=正前方）
        opp_lat: 对手在自身根朝向系下的侧向坐标（m，正=左侧）
        step: 全局步数，用于交替左右手
        cfg: 专家参数

    Returns:
        (action(225,), info_dict)
    """
    cfg = cfg or ExpertConfig()
    a = np.asarray(base, dtype=np.float64).reshape(5, 5, 9).copy()

    dist = float(np.hypot(opp_fwd, opp_lat))
    bearing = float(np.arctan2(opp_lat, opp_fwd)) if dist > 1e-6 else 0.0

    info = {"dist": dist, "bearing": bearing, "mode": "approach", "arm": None}

    if dist < cfg.punch_range and abs(bearing) < cfg.punch_angle:
        arm = SLOT_LEFT_WRIST if (step // cfg.punch_period) % 2 == 0 else SLOT_RIGHT_WRIST
        a[:, arm, 0] = cfg.fwd
        a[:, arm, 1] = cfg.lat * LAT_SIGN[arm]
        a[:, arm, 2] = cfg.up
        info["mode"] = "punch"
        info["arm"] = "left" if arm == SLOT_LEFT_WRIST else "right"
    elif dist >= cfg.punch_range:
        # 还没进入出拳距离：在策略行走底座上补一点前推，帮助压近到出拳范围
        a[:, SLOT_PELVIS, 0] += cfg.reach_gain
        info["mode"] = "close-in"

    return a.reshape(ACTION_DIM).astype(np.float32), info
