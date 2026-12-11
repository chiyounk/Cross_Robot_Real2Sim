#!/usr/bin/env bash
# Run one Mirage robosuite benchmark config with the official runner. Usage: run_mirage.sh CONFIG.yaml LOG
B=/mnt/data-hdd/chiyounk/xbench2
export PATH=$B/venv_mirage/bin:$PATH MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES=0
cd $B/ext/mirage/mirage/mirage/benchmark/robosuite
s=$(date +%s)
python3 run_robosuite_benchmark.py --config "$1" -y > "$2" 2>&1
echo "exit $? secs $(( $(date +%s)-s ))" >> "$2"
