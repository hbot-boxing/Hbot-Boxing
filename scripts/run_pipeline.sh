#!/usr/bin/env bash
# 一键跑完整条评测链：训练 → 导出 ONNX → 20 局对局 → 汇总报告。
#
# 用法：
#   scripts/run_pipeline.sh --tag exp60f --start /mnt/hbotdata/tmp/boxing-rl-left150/model_150.pt
#   scripts/run_pipeline.sh --tag exp60f --start <ckpt> --skip-train      # 只导出+评测
#   scripts/run_pipeline.sh --tag exp60f --start <ckpt> --skip-eval       # 只训练+导出
#
# 任一步失败立即停止，并打印该步日志路径。
set -uo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HB_PY_DEFAULT="$HOME/hb-env/bin/python"

TAG=""
START=""
UPDATES=150
ENVS=64
MODE="selfplay"
SEED=42
CKPT_NAME=""
SKIP_TRAIN=0
SKIP_EVAL=0
EXTRA_OPPONENTS=()

usage() {
  sed -n '2,9p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'
}

while [ $# -gt 0 ]; do
  case "$1" in
    --tag)        TAG="$2"; shift 2 ;;
    --start)      START="$2"; shift 2 ;;
    --updates)    UPDATES="$2"; shift 2 ;;
    --envs)       ENVS="$2"; shift 2 ;;
    --mode)       MODE="$2"; shift 2 ;;
    --seed)       SEED="$2"; shift 2 ;;
    --ckpt)       CKPT_NAME="$2"; shift 2 ;;
    --opponent)   EXTRA_OPPONENTS+=("$2"); shift 2 ;;
    --skip-train) SKIP_TRAIN=1; shift ;;
    --skip-eval)  SKIP_EVAL=1; shift ;;
    -h|--help)    usage; exit 0 ;;
    *) echo "未知参数：$1（-h 看用法）" >&2; exit 2 ;;
  esac
done

[ -n "$TAG" ] || { echo "缺少 --tag（用于命名输出目录与报告）" >&2; exit 2; }
[ -n "$START" ] || { echo "缺少 --start（起点 checkpoint 路径）" >&2; exit 2; }
[ -f "$START" ] || { echo "起点 checkpoint 不存在：$START" >&2; exit 2; }

OUTDIR="/mnt/hbotdata/tmp/boxing-rl-$TAG"
LOGDIR="$REPO/outputs/logs"
EVALROOT="$REPO/outputs/eval/$TAG"
ONNX="/mnt/hbotdata/tmp/ours_$TAG.onnx"
mkdir -p "$LOGDIR" "$EVALROOT"

step() { printf '\n[%s] %s\n' "$(date +%H:%M:%S)" "$*"; }
die()  { printf '\n[失败] %s\n' "$*" >&2; exit 1; }

# ── 固定对手表（10 个，红蓝各一局 = 20 局）──────────────────────────────
OPP_NAMES=(atk11 ours_left150 ours_standing150b ours_selfplay93 ours_exp46
           atk4_1100 eng3_1300 face1_1600 sc1100 velonly_100)
OPP_FILES=(/mnt/hbotdata/tmp/atk11.onnx
           /mnt/hbotdata/tmp/ours_left150.onnx
           /mnt/hbotdata/tmp/ours_standing150b.onnx
           /mnt/hbotdata/tmp/ours_selfplay93.onnx
           /mnt/hbotdata/tmp/ours_exp46.onnx
           "$REPO/models/atk4_1100_20261109.onnx"
           "$REPO/models/eng3_1300_20261109.onnx"
           "$REPO/models/face1_1600_20261109.onnx"
           "$REPO/models/sc1100_20261109.onnx"
           "$REPO/models/velonly_100_20261109.onnx")

# ── 第 1 步：训练 ─────────────────────────────────────────────────────
if [ "$SKIP_TRAIN" -eq 0 ]; then
  step "1/4 训练：$TAG（$UPDATES 轮 / $ENVS 环境 / $MODE / seed $SEED）"
  step "     输出 $OUTDIR"
  step "     日志 $LOGDIR/${TAG}_train.log"
  # train_env.sh 注入 MALLOC_* / OMP_NUM_THREADS / PYTHONPATH，必须在子 shell 里 source
  (
    source "$REPO/scripts/train_env.sh"
    cd "${HB_HOLOMOTION:-/mnt/hbotdata/tmp/HoloMotion}" || exit 1
    exec "${HB_PY:-$HB_PY_DEFAULT}" -m holoboxing.training.train_rl \
      --assets "$HB_HOLOMOTION/thirdparties/HoloMotion_assets/holoboxing" \
      --lower "$HB_HOLOMOTION/models/holomotion-v2" \
      --amp-motions /mnt/hbotdata/tmp/amp_prepared/amp-data/prepared \
      --policy-checkpoint "$START" \
      --output "$OUTDIR" \
      --updates "$UPDATES" \
      --seed "$SEED" \
      --training-mode "$MODE" \
      --num-envs "$ENVS" \
      --opponent-pool-capacity 8 \
      --opponent-refresh-updates 32 \
      --opponent-seed-checkpoints \
          /mnt/hbotdata/tmp/boxing-rl-left150/model_150.pt \
          /mnt/hbotdata/tmp/boxing-rl-standing150b/model_150.pt \
          /mnt/hbotdata/tmp/boxing-rl-selfplay93/model_150.pt \
      --opponent-external-checkpoints \
          /mnt/hbotdata/tmp/home-downloads/atk11-final/checkpoint.pt
  ) > "$LOGDIR/${TAG}_train.log" 2>&1
  rc=$?
  [ $rc -eq 0 ] || die "训练退出码 $rc，看 $LOGDIR/${TAG}_train.log"
  step "     训练完成"
else
  step "1/4 训练：已跳过（--skip-train）"
fi

# ── 第 2 步：导出 ONNX ────────────────────────────────────────────────
CKPT="${CKPT_NAME:-model_$UPDATES.pt}"
[ -f "$OUTDIR/$CKPT" ] || die "找不到 checkpoint：$OUTDIR/$CKPT（用 --ckpt 指定文件名）"
step "2/4 导出 ONNX：$CKPT → $ONNX"
(
  source "$REPO/scripts/train_env.sh"
  cd "${HB_HOLOMOTION:-/mnt/hbotdata/tmp/HoloMotion}" || exit 1
  exec "${HB_PY:-$HB_PY_DEFAULT}" -m holoboxing.training.export \
    --checkpoint "$OUTDIR/$CKPT" --output "$ONNX"
) > "$LOGDIR/${TAG}_export.log" 2>&1
rc=$?
[ $rc -eq 0 ] || die "导出失败，看 $LOGDIR/${TAG}_export.log"
grep -iE "max_abs|位置|旋转" "$LOGDIR/${TAG}_export.log" | tail -3
step "     导出完成：$(stat -c %s "$ONNX") 字节"

if [ "$SKIP_EVAL" -eq 1 ]; then
  step "3/4 评测：已跳过（--skip-eval）"
  step "4/4 汇总：已跳过"
  echo
  echo "产物：$ONNX"
  exit 0
fi

# ── 第 3 步：20 局对局 ────────────────────────────────────────────────
IMG="horizonrobotics/holomotion:holoboxing-eval-v12-amd64"
WARP_CACHE="$HOME/.cache/warp/1.11.0"
command -v docker >/dev/null || die "没有 docker，评测跑不了"
[ -d "$WARP_CACHE" ] || die "缺少 warp 缓存 $WARP_CACHE（容器内会重编译，内存可能不够）"

play() {  # play <对手onnx> <对手名> <red|blue>
  local opp=$1 name=$2 side=$3
  local out="$EVALROOT/$name/$side"
  if [ -f "$out/match.json" ]; then echo "  跳过 $name/$side（已有结果）"; return 0; fi
  mkdir -p "$out"
  local red=$opp blue=$ONNX
  [ "$side" = "blue" ] && { red=$ONNX; blue=$opp; }
  docker run --rm --read-only --tmpfs /tmp:rw,exec --user "$(id -u):$(id -g)" \
    --network none --gpus device=0 -e MALLOC_ARENA_MAX=2 -e WARP_CACHE_PATH=/wp_cache \
    -v "$red":/inputs/red.onnx:ro -v "$blue":/inputs/blue.onnx:ro \
    -v "$WARP_CACHE":/wp_cache -v "$out":/results "$IMG" \
    match /inputs/red.onnx /inputs/blue.onnx --output-dir /results > "$out/run.log" 2>&1
  local rc=$?
  local score
  score=$(python3 -c "
import json
try:
    s = json.load(open('$out/match.json'))['summary']
    ours, opp = (0, 1) if '$side' == 'red' else (1, 0)
    print(f\"比分 {s['final_score'][ours]}:{s['final_score'][opp]}  \"
          f\"有效手击 我方{s['hit_count'][ours]}/对手{s['hit_count'][opp]}  {s['end_reason']}\")
except Exception:
    print('无结果')
" 2>/dev/null)
  echo "  $name/$side rc=$rc $score"
  return $rc
}

step "3/4 评测：20 局（10 对手 × 红蓝），结果写 $EVALROOT"
for i in "${!OPP_NAMES[@]}"; do
  [ -f "${OPP_FILES[$i]}" ] || { echo "  缺少对手 ${OPP_NAMES[$i]}：${OPP_FILES[$i]}，跳过"; continue; }
  for side in red blue; do play "${OPP_FILES[$i]}" "${OPP_NAMES[$i]}" "$side"; done
done
for opp in "${EXTRA_OPPONENTS[@]:-}"; do
  [ -n "$opp" ] || continue
  [ -f "$opp" ] || { echo "  缺少附加对手：$opp，跳过"; continue; }
  for side in red blue; do play "$opp" "$(basename "$opp" .onnx)" "$side"; done
done

# ── 第 4 步：汇总 ─────────────────────────────────────────────────────
step "4/4 汇总报告"
mapfile -t MATCHES < <(find "$EVALROOT" -name match.json | sort)
[ ${#MATCHES[@]} -gt 0 ] || die "一局都没有产出 match.json，看 $EVALROOT/*/*/run.log"
mkdir -p "$REPO/outputs/report/$TAG"
python3 "$REPO/tools/analyze_match.py" --input "${MATCHES[@]}" \
  --label "$TAG" --output "$REPO/outputs/report/$TAG" \
  > "$LOGDIR/${TAG}_report.log" 2>&1
rc=$?
[ $rc -eq 0 ] || die "汇总失败（退出码 $rc），看 $LOGDIR/${TAG}_report.log"

echo
echo "完成 $TAG："
echo "  ONNX    $ONNX"
echo "  评测    $EVALROOT（${#MATCHES[@]} 局）"
echo "  报告    $REPO/outputs/report/$TAG/"
echo "  日志    $LOGDIR/${TAG}_{train,export,report}.log"
