#!/usr/bin/env bash
# Repo benchmark pipeline on robosuite (Mirage targets). Usage: run_xr2s.sh LOG xb_run.py-args...
B=/mnt/data-hdd/chiyounk/xbench2
export PATH=$B/venv_mirage/bin:$PATH MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
       HF_HOME=/mnt/data-hdd/chiyounk/vla_setup/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
LOG=$1; shift
cd $B/repo_adapter; s=$(date +%s)
python3 -u xb_run.py "$@" >> "$LOG" 2>&1 < /dev/null
echo "exit $? secs $(( $(date +%s)-s ))" >> "$LOG"
