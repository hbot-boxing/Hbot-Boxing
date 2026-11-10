#!/usr/bin/env python3
"""录一段探针回放：策略接近 + 腕偏移出拳，导出 replay.hdf5 供 viewer 播放。

流程：
  1. 与 probe_punch_feasibility 相同的场景（对手在 1.0 m）
  2. 前段用纯策略接近，后段叠加左右腕 +0.30 m
  3. 逐帧记录 root_pos / root_quat / dof_pos，组装 match.json
  4. 调官方 export() 生成 replay.hdf5

用法：
    source scripts/train_env.sh && $HB_PY tools/probe_punch_replay.py
    ./holoboxing/run.sh --view outputs/probe_punch/replay.hdf5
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
    build_env,
    load_policy,
    setup_scene,
    _setup_import_paths,
)

ONNX = "/mnt/hbotdata/tmp/sl_walk_v4_800ep/sl_walk_v4.onnx"
TEMPLATE = ROOT / "outputs/eval/match_01_02/match.json"
OUTDIR = ROOT / "outputs/probe_punch"
APPROACH_STEPS = 300
PUNCH_STEPS = 60
PUNCH_DX = 0.50
PUNCH_PERIOD = 24   # 每 24 帧（0.48s）一拳，左右交替
PUNCH_HOLD = 8      # 每拳保持 8 帧（0.16s），给下控足够时间跟随
OPP_XY = (1.0, 0.0)
DT_NS = 20_000_000


def body_pos(env):
    import warp as wp

    arr = wp.to_torch(env.physics.data.xpos).cpu().numpy()
    return arr[0] if arr.ndim == 3 else arr


_IDX = {}
DIAG = []


def body_ids(env):
    if not _IDX:
        bn = env.scene["robot_A"].body_names
        _IDX["lw"] = int(env.physics.body_ids[0, bn.index("left_wrist_yaw_link")])
        _IDX["rw"] = int(env.physics.body_ids[0, bn.index("right_wrist_yaw_link")])
        _IDX["pv"] = int(env.physics.body_ids[0, bn.index("pelvis")])
    return _IDX


def record(env, obs, sess, name, punch, frames, t0):
    if obs is None:
        act = np.zeros((1, 225), np.float32)
        act_b = np.zeros((1, 225), np.float32)
    else:
        act = sess.run(None, {
            name: obs["robot_A"]["task_policy"].detach().cpu().numpy().astype(np.float32)
        })[0]
        act_b = sess.run(None, {
            name: obs["robot_B"]["task_policy"].detach().cpu().numpy().astype(np.float32)
        })[0]
    a = act.reshape(1, 5, 5, 9).copy()
    fired = False
    if punch:
        # 维度顺序 (帧, link, 9)，link 1/2 = 左/右手腕，分量 0 = 根朝向系前方
        # 只在脉冲窗口内单臂前伸，其余帧保持策略原输出
        i = len(frames)
        if i % PUNCH_PERIOD < PUNCH_HOLD:
            link = 1 if (i // PUNCH_PERIOD) % 2 == 0 else 2
            a[:, :, link, 0] += PUNCH_DX
            fired = True
    obs, _, _, _ = env.step({
        "robot_A": torch.as_tensor(a.reshape(1, 225), device=env.device),
        "robot_B": torch.as_tensor(act_b.reshape(1, 225), device=env.device),
    })

    i = len(frames)
    if punch:
        ids = body_ids(env)
        p = body_pos(env)
        DIAG.append({
            "frame": i,
            "lw_x": float(p[ids["lw"]][0]),
            "lw_z": float(p[ids["lw"]][2]),
            "rw_x": float(p[ids["rw"]][0]),
            "rw_z": float(p[ids["rw"]][2]),
            "pelvis_z": float(p[ids["pv"]][2]),
            "fired": fired,
        })

    import warp as wp

    qpos = wp.to_torch(env.physics.data.qpos).cpu().numpy()
    qpos = qpos[0] if qpos.ndim == 2 else qpos
    i = len(frames)
    frames.append({
        "dof_pos": [qpos[7:36].tolist(), qpos[43:72].tolist()],
        "action_raw": [qpos[7:36].tolist(), qpos[43:72].tolist()],
        "root_pos": [qpos[0:3].tolist(), qpos[36:39].tolist()],
        "root_quat": [qpos[3:7].tolist(), qpos[39:43].tolist()],
        "events": [],
        "score": [0, 0],
        "control_step_start_ns": t0 + i * DT_NS,
        "control_step_end_ns": t0 + i * DT_NS + DT_NS // 2,
        "competitor_sanitization": [
            {"nonfinite_components": 0, "orientation_fallback_slots": 0},
            {"nonfinite_components": 0, "orientation_fallback_slots": 0},
        ],
        "competitor_sanitization_ns": [0, 0],
        "contacts": [],
    })
    return obs


def main():
    _setup_import_paths()
    from holoboxing.evaluation.export_hdf5 import export

    env = build_env()
    sess, name, _ = load_policy(ONNX, use_cuda=True)
    setup_scene(env, opp_xy=OPP_XY, warmup=10)

    frames = []
    t0 = 1_000_000_000
    obs = None
    for _ in range(APPROACH_STEPS):
        obs = record(env, obs, sess, name, False, frames, t0)
    print(f"[接近] {APPROACH_STEPS} 帧已录")
    for _ in range(PUNCH_STEPS):
        obs = record(env, obs, sess, name, True, frames, t0)
    print(f"[出拳] {PUNCH_STEPS} 帧已录，共 {len(frames)} 帧")

    OUTDIR.mkdir(parents=True, exist_ok=True)
    meta = json.loads(TEMPLATE.read_text())["metadata"]
    meta["match_id"] = "probe_punch"
    meta["num_rounds"] = 1
    meta["round_duration_s"] = len(frames) * 0.02
    meta["match_completed"] = True

    payload = {
        "metadata": meta,
        "frames": frames,
        "summary": {"final_score": [0, 0], "winner": None, "model_id": ["red", "blue"]},
    }
    source = OUTDIR / "match.json"
    source.write_text(json.dumps(payload))
    print(f"[写入] {source}")
    (OUTDIR / "wrist_diag.json").write_text(json.dumps(DIAG, indent=1))
    print(f"[诊断] {len(DIAG)} 帧 -> {OUTDIR / 'wrist_diag.json'}")
    target = OUTDIR / "replay.hdf5"
    if target.exists():
        target.unlink()
    result = export(source, target)
    print(f"[导出] {result}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
