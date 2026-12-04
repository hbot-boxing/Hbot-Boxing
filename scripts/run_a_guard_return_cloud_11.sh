#!/usr/bin/env bash
set -uo pipefail
root=/root/autodl-tmp/hbot
export PYTHONPATH="$root"
export PYTHONUNBUFFERED=1
export MALLOC_ARENA_MAX=2
export MALLOC_TRIM_THRESHOLD_=131072
export MALLOC_MMAP_THRESHOLD_=131072
export OMP_NUM_THREADS=1
export HOLOBOXING_REWARD_SET="$root/configs/rewards_a_guard_return_08.json"
export WARP_CACHE_PATH=/root/autodl-tmp/warp-cache
log="$root/logs/a_guard_return_cloud_11.log"
out="$root/boxing-rl-a-guard-return-cloud-11"
mkdir -p "$root/logs"
if [ -e "$out" ] || compgen -G "$root/logs/a_guard_return_cloud_11.*" > /dev/null; then
  printf 'Output or log already exists; refusing overwrite\n' >&2
  exit 1
fi
nvidia-smi --query-gpu=timestamp,memory.used,utilization.gpu --format=csv,noheader,nounits -l 2 > "$root/logs/a_guard_return_cloud_11.vram.csv" &
monitor_pid=$!
trap 'kill "$monitor_pid" 2>/dev/null || true' EXIT
/root/autodl-tmp/hbot-env/bin/python -u -m holoboxing.training.train_rl \
  --assets "$root/thirdparties/HoloMotion_assets/holoboxing" \
  --lower "$root/models/holomotion-v2" \
  --amp-motions "$root/amp_prepared/amp-data/prepared" \
  --resume "$root/boxing-rl-a-guard-return-cloud-07/model_1269.pt" \
  --config "$root/boxing-rl-a-guard-return-cloud-07/config.json" \
  --training-mode paired --num-envs 2048 --updates 300 --device cuda:0 \
  --allow-resume-code-change \
  --output "$out" > "$log" 2>&1 &
train_pid=$!
printf '%s\n' "$train_pid" > "$root/logs/a_guard_return_cloud_11.pid"
wait "$train_pid"
rc=$?
printf '%s\n' "$rc" > "$root/logs/a_guard_return_cloud_11.exitcode"
printf '\nTRAIN_EXIT_CODE=%s\n' "$rc" >> "$log"
exit "$rc"
