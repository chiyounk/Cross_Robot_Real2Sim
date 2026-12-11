#!/usr/bin/env bash
# Run one Mirage config with the SmolVLA source policy (256x256 cameras). MODE env: naive|simcp|oracle (config must match: naive:true for naive/simcp).
# Usage: run_mirage_vla.sh CONFIG.yaml LOG [simcp]
B=/mnt/data-hdd/chiyounk/xbench2
export PATH=$B/venv_mirage/bin:$PATH MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES=0 \
       XB_CAM=256 XB_VLA_ROOT=$B/train HF_HUB_OFFLINE=1 HF_HOME=/mnt/data-hdd/chiyounk/vla_setup/hf XB_SIMCP_DILATE=0
[ "$3" = simcp ] && export XB_SIMCP=1
cd $B/mirage_vla
s=$(date +%s)
python3 run_robosuite_benchmark.py --config "$1" -y > "$2" 2>&1 < /dev/null
echo "exit $? secs $(( $(date +%s)-s ))" >> "$2"
