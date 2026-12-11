#!/usr/bin/env bash
# run_reeval.sh CELL_SEED  (e.g. can_UR5e_s0): traced re-evaluation of frozen xr2s_runs checkpoints for failure taxonomy
B=/mnt/data-hdd/chiyounk/xbench2; J=$1
export PATH=$B/venv_mirage/bin:$PATH MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 \
       HF_HOME=/mnt/data-hdd/chiyounk/vla_setup/hf PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True OMP_NUM_THREADS=3
cd $B/analysis; s=$(date +%s)
python3 -u xb_reeval.py --run-dir $B/xr2s_runs/$J --out $B/analysis/reeval/$J \
  pretrained:0 b_feasible_lora:0 fixed_source_train:4 our_full:4 fixed_source_train:16 our_full:16 >> $B/logs/reeval/$J.log 2>&1 < /dev/null
echo "exit $? secs $(( $(date +%s)-s ))" >> $B/logs/reeval/$J.log
