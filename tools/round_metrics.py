"""单局对局指标：有效手击 / 摔倒 / 射程内时长 / 出拳次数。

只读分析工具，不修改任何产物。用法：

    python tools/round_metrics.py --match m1/match.json --ours red \
                                 --match m2/match.json --ours blue

输出每局一行 JSON 与一张汇总表；`--json <path>` 可另存完整结果。

关节下标全部读自 match.json 的 `metadata.dof_names`，不靠命名顺序推断
（实测该顺序与 `JOINT_NAMES` 不同：metadata 里先左腿后右腿，JOINT_NAMES 是左右交替）。

「手臂摆动事件」是**诊断量，不是判据**：单侧手臂伸展度（肩 pitch + 肘）在 0.2 s
窗口内的变化量绝对值超过阈值（默认 1.5 rad）记一次，按 ≥200 ms 归并，左右手分别计数。
实测该量无法区分「有效出拳」与「乱挥」——基线我方 46 次/60 s 却只命中 4 次，而 atk11
仅 0 次却命中 50 次。因此第 4 级判据仍只用官方三项：有效手击、摔倒、比分（见 06 §7.7）。
"""

import argparse
import json
from pathlib import Path

import numpy as np

BURST_GAP_S = 0.2
EXT_WINDOW_S = 0.2
ARM_JOINTS = {
    "left": ("left_shoulder_pitch_joint", "left_elbow_joint"),
    "right": ("right_shoulder_pitch_joint", "right_elbow_joint"),
}


def load_frames(path):
    payload = json.loads(Path(path).read_text())
    return payload, payload["frames"], payload["metadata"], payload.get("summary", {})


def joint_indices(dof_names, hand):
    names = ARM_JOINTS[hand]
    missing = [n for n in names if n not in dof_names]
    if missing:
        raise SystemExit(f"dof_names 缺少关节：{missing}")
    return [dof_names.index(n) for n in names]


def count_bursts(flags, fps, gap_s=BURST_GAP_S):
    """把布尔帧序列按最小间隔归并成事件数。"""
    gap = max(1, int(round(gap_s * fps)))
    count = 0
    last = -10**9
    for idx, active in enumerate(flags):
        if active and idx - last >= gap:
            count += 1
            last = idx
    return count


def analyze(match_path, ours, punch_thr):
    payload, frames, meta, summary = load_frames(match_path)
    fps = float(meta.get("control_hz") or 50.0)
    dof_names = list(meta["dof_names"])
    side = 0 if ours == "red" else 1
    other = 1 - side

    dof = np.array([frame["dof_pos"] for frame in frames], dtype=float)  # (T,2,J)
    root = np.array([frame["root_pos"] for frame in frames], dtype=float)  # (T,2,3)

    dist = np.linalg.norm(root[:, 0, :2] - root[:, 1, :2], axis=1)
    in_range_s = float((dist <= 0.9).sum() / fps)
    in_range_s_12 = float((dist <= 1.2).sum() / fps)

    arm_events = {}
    stats = {}
    window = max(1, int(round(EXT_WINDOW_S * fps)))
    for hand in ("left", "right"):
        idx = joint_indices(dof_names, hand)
        ext = dof[:, side, :][:, idx].sum(axis=1)
        delta = np.abs(ext[window:] - ext[:-window])
        active = np.concatenate([np.zeros(window, bool), delta >= punch_thr])
        arm_events[hand] = count_bursts(active, fps)
        stats[hand] = {
            "p50": float(np.percentile(delta, 50)),
            "p90": float(np.percentile(delta, 90)),
            "p99": float(np.percentile(delta, 99)),
            "max": float(delta.max()),
            "frames_over_thr": int((delta >= punch_thr).sum()),
        }

    hits = summary.get("hit_count") or [0, 0]
    falls = summary.get("fall_count") or [0, 0]
    ko = summary.get("ko_count") or [0, 0]
    score = summary.get("final_score") or (payload.get("frames") and payload["frames"][-1].get("score")) or [0, 0]

    return {
        "match": str(match_path),
        "ours": ours,
        "end_reason": summary.get("end_reason"),
        "score": [int(score[side]), int(score[other])],
        "hits": [int(hits[side]), int(hits[other])],
        "falls": [int(falls[side]), int(falls[other])],
        "ko": [int(ko[side]), int(ko[other])],
        "in_range_s": round(in_range_s, 1),
        "in_range_s_le1p2": round(in_range_s_12, 1),
        "dist_median_m": round(float(np.median(dist)), 2),
        "dist_min_m": round(float(dist.min()), 2),
        "arm_events": arm_events,
        "arm_events_total": arm_events["left"] + arm_events["right"],
        "arm_activity_stats": stats,
        "frames": len(frames),
        "fps": fps,
        "punch_thr": punch_thr,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--match", action="append", required=True, help="match.json 路径，可重复")
    parser.add_argument("--ours", action="append", required=True, choices=("red", "blue"), help="与 --match 一一对应")
    parser.add_argument("--punch-thr", type=float, default=1.5, help="手臂伸展度 0.2 s 变化阈值 rad（诊断量）")
    parser.add_argument("--json", default=None, help="把完整结果写到该路径")
    args = parser.parse_args()

    if len(args.match) != len(args.ours):
        raise SystemExit("--match 与 --ours 数量必须一致")

    rows = [analyze(m, o, args.punch_thr) for m, o in zip(args.match, args.ours)]

    header = ("局", "我方", "比分(我:敌)", "我方命中", "我方被打", "摔倒", "KO",
              "射程内 s", "间距中位", "摆臂 左*", "摆臂 右*", "摆臂合计*")
    print("（* 为诊断量，非判据）")
    print(" | ".join(header))
    for i, r in enumerate(rows, 1):
        print(" | ".join(str(v) for v in (
            i, r["ours"], f'{r["score"][0]}:{r["score"][1]}', r["hits"][0], r["hits"][1],
            r["falls"][0], r["ko"][0], r["in_range_s"], r["dist_median_m"],
            r["arm_events"]["left"], r["arm_events"]["right"], r["arm_events_total"],
        )))

    total_hits = sum(r["hits"][0] for r in rows)
    total_taken = sum(r["hits"][1] for r in rows)
    total_falls = sum(r["falls"][0] for r in rows)
    total_arm = sum(r["arm_events_total"] for r in rows)
    mean_in_range = sum(r["in_range_s"] for r in rows) / len(rows)
    print(f"\n合计：我方命中 {total_hits} ｜ 被打 {total_taken} ｜ 摔倒 {total_falls} "
          f"｜ 射程内均值 {mean_in_range:.1f} s ｜ 摆臂事件 {total_arm}（诊断）")

    if args.json:
        Path(args.json).write_text(json.dumps({"rows": rows, "punch_thr": args.punch_thr}, indent=2, ensure_ascii=False))
        print(f"已写 {args.json}")


if __name__ == "__main__":
    main()
