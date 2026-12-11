#!/usr/bin/env bash
# Run one Mirage config in ROS-free cross-painting mode (config must have naive: true). Usage: run_mirage_simcp.sh CONFIG.yaml LOG
B=/mnt/data-hdd/chiyounk/xbench2
export PATH=$B/venv_mirage/bin:$PATH MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES=0 XB_SIMCP=1 XB_SIMCP_DILATE=0
cd $B/mirage_simcp
s=$(date +%s)
python3 run_robosuite_benchmark.py --config "$1" -y > "$2" 2>&1 < /dev/null
echo "exit $? secs $(( $(date +%s)-s ))" >> "$2"
