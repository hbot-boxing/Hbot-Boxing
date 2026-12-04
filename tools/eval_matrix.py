"""多局评测矩阵：同一权重对多个固定对手、红蓝各半，输出均值与波动。

**为什么不是「N 个种子」**：实测官方镜像的 `match` 在相同输入下**逐位可复现**
（同一权重对同一对手重复跑两局，比分为 4:50 与 1:26 的对应局完全一致）。
因此重复同配置不产生方差，波动只能来自「对手不同」。本脚本用对手集合替代种子：
每个对手打红、蓝各一局，输出逐对手与总体的均值/标准差/极差。

用法：
    python tools/eval_matrix.py --onnx ours.onnx --label exp47 \
        --opponent /mnt/hbotdata/tmp/atk11.onnx \
        --opponent /home/yjh/H-Bot/models/atk4_1100_20261109.onnx

逐局写 `outputs/eval/<label>/games.jsonl`（可断点续跑），汇总写 `summary.json`。
"""

import argparse
import hashlib
import json
import statistics
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE = "horizonrobotics/holomotion:holoboxing-eval-v12-amd64"
WARP_CACHE = str(Path.home() / ".cache/warp/1.11.0")
DEFAULT_OPPONENT = "/mnt/hbotdata/tmp/atk11.onnx"


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_game(onnx, opponent, side, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    red, blue = (onnx, opponent) if side == "red" else (opponent, onnx)
    uid = subprocess.check_output(["id", "-u"], text=True).strip()
    gid = subprocess.check_output(["id", "-g"], text=True).strip()
    cmd = [
        "docker", "run", "--rm", "--read-only", "--tmpfs", "/tmp:rw,exec",
        "--user", f"{uid}:{gid}", "--network", "none", "--gpus", "device=0",
        "-e", "MALLOC_ARENA_MAX=2", "-e", "WARP_CACHE_PATH=/wp_cache",
        "-v", f"{red}:/inputs/red.onnx:ro", "-v", f"{blue}:/inputs/blue.onnx:ro",
        "-v", f"{WARP_CACHE}:/wp_cache", "-v", f"{out_dir}:/results",
        IMAGE, "match", "/inputs/red.onnx", "/inputs/blue.onnx", "--output-dir", "/results",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    payload = json.loads((out_dir / "match.json").read_text())
    summary = payload.get("summary", {})
    index = 0 if side == "red" else 1
    other = 1 - index
    frames = payload.get("frames") or []
    fps = float(payload["metadata"].get("control_hz") or 50.0)
    near = 0
    for frame in frames:
        a, b = frame["root_pos"][0], frame["root_pos"][1]
        near += 1 if ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5 <= 0.9 else 0
    hits = summary.get("hit_count") or [0, 0]
    falls = summary.get("fall_count") or [0, 0]
    score = summary.get("final_score") or frames[-1].get("score") or [0, 0]
    return {
        "side": side,
        "hits": int(hits[index]),
        "taken": int(hits[other]),
        "falls": int(falls[index]),
        "ko": int((summary.get("ko_count") or [0, 0])[index]),
        "score": [int(score[index]), int(score[other])],
        "in_range_s": round(near / fps, 1),
        "frames": len(frames),
        "end_reason": summary.get("end_reason"),
        "dir": str(out_dir),
    }


def stats(games, key):
    values = [g[key] for g in games]
    return {
        "mean": round(statistics.mean(values), 2),
        "std": round(statistics.pstdev(values), 2),
        "min": min(values),
        "max": max(values),
    }


def aggregate(games):
    return {key: stats(games, key) for key in ("hits", "taken", "falls", "in_range_s")}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", required=True)
    parser.add_argument("--opponent", action="append", default=None, help="可重复；默认 atk11")
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    opponents = args.opponent or [DEFAULT_OPPONENT]
    out_root = Path(args.out or (ROOT / "outputs" / "eval" / args.label))
    out_root.mkdir(parents=True, exist_ok=True)
    log_path = out_root / "games.jsonl"
    done = set()
    if log_path.exists():
        for line in log_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                done.add((record["opponent"], record["side"]))

    model_hash = sha256(args.onnx)
    total = len(opponents) * 2

    with log_path.open("a") as log:
        for opponent in opponents:
            name = Path(opponent).stem
            for side in ("red", "blue"):
                if (opponent, side) in done:
                    continue
                game_dir = out_root / name / side
                record = run_game(args.onnx, opponent, side, game_dir)
                record.update({
                    "opponent": opponent,
                    "opponent_name": name,
                    "model_sha256": model_hash,
                })
                log.write(json.dumps(record, ensure_ascii=False) + "\n")
                log.flush()
                done.add((opponent, side))
                print(f"{name:24s} {side:4s} hit={record['hits']:3d} taken={record['taken']:3d} "
                      f"fall={record['falls']} ir={record['in_range_s']:5.1f}s "
                      f"({len(done)}/{total})", flush=True)

    games = [json.loads(line) for line in log_path.read_text().splitlines() if line.strip()]
    per_opponent = {}
    for name in sorted({g["opponent_name"] for g in games}):
        per_opponent[name] = aggregate([g for g in games if g["opponent_name"] == name])
    summary = {
        "label": args.label,
        "onnx": args.onnx,
        "model_sha256": model_hash,
        "games": len(games),
        "protocol": "每对手红蓝各 1 局；官方 match 可复现，不用重复批次充当种子",
        "aggregate": aggregate(games),
        "per_opponent": per_opponent,
    }
    (out_root / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    agg = summary["aggregate"]
    print(f"\n{args.label}: {len(games)} 局 | 命中 {agg['hits']['mean']}±{agg['hits']['std']} "
          f"[{agg['hits']['min']}~{agg['hits']['max']}] "
          f"| 被打 {agg['taken']['mean']}±{agg['taken']['std']} "
          f"| 摔倒 {agg['falls']['mean']}±{agg['falls']['std']} "
          f"| 射程内 {agg['in_range_s']['mean']}±{agg['in_range_s']['std']} s")
    print(f"汇总写入 {out_root / 'summary.json'}")


if __name__ == "__main__":
    main()
