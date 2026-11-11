#!/usr/bin/env bash
# InterHuman → G1 重定向的环境变量（source 使用，不要直接执行）。
#
#   source scripts/retarget_env.sh
#   $HB_RETARGET_PY -m holoboxing.data retarget \
#     --source "$HB_INTERHUMAN_RAW" \
#     --output "$HB_INTERHUMAN_CONVERTED" \
#     --smpl-model "$HB_SMPL_MODEL" \
#     --assets "$HB_ASSETS" \
#     --device cuda:0 --iterations 4 --limit-clips 3
#
# 说明：重定向要 warp 1.12 + Newton 1.0，与训练环境（warp 1.11）互斥，
# 因此单独 venv；不要用 $HB_PY 跑重定向，也不要用本解释器跑训练。

export HB_HOLOMOTION="${HB_HOLOMOTION:-/mnt/hbotdata/tmp/HoloMotion}"
export HB_RETARGET_PY="${HB_RETARGET_PY:-/mnt/hbotdata/tmp/venvs/hb-retarget/bin/python}"
export HB_INTERHUMAN_RAW="${HB_INTERHUMAN_RAW:-$HB_HOLOMOTION/holoboxing/data/raw/InterHuman}"
export HB_INTERHUMAN_CONVERTED="${HB_INTERHUMAN_CONVERTED:-$HB_HOLOMOTION/holoboxing/data/converted/InterHuman}"
export HB_ASSETS="${HB_ASSETS:-$HB_HOLOMOTION/thirdparties/HoloMotion_assets/holoboxing}"
# 需自行从 https://smpl.is.tue.mpg.de/ 下载 SMPL_python_v.1.1.0.zip 并解压到
# $HB_HOLOMOTION/thirdparties/smpl_models/（该目录不随仓库分发）
export HB_SMPL_MODEL="${HB_SMPL_MODEL:-$HB_HOLOMOTION/thirdparties/smpl_models/SMPL_python_v.1.1.0/smpl/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl}"

export PYTHONPATH="$HB_HOLOMOTION${PYTHONPATH:+:$PYTHONPATH}"
export WARP_CACHE_PATH="${WARP_CACHE_PATH:-$HOME/.cache/warp/1.12.0}"
