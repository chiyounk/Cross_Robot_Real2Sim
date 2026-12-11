#!/usr/bin/env bash
# Panda-only evaluation of the SmolVLA source policy (standalone source server, no target). Usage: run_vla_source.sh TASK SEED OUTDIR LOG
B=/mnt/data-hdd/chiyounk/xbench2; M=$B/ext/mirage/mirage/mirage/models
export PATH=$B/venv_mirage/bin:$PATH MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES=0 XB_CAM=256 XB_VLA_ROOT=$B/train HF_HUB_OFFLINE=1
case $1 in lift) A=$M/lift/image_proprio/model_epoch_350_Lift_success_0.98.pth; H=300;; can) A=$M/can/image_proprio/model_epoch_160_PickPlaceCan_success_0.94.pth; H=500;; esac
mkdir -p $3; cd $B/mirage_vla; s=$(date +%s)
python3 evaluate_policy_demo_source_robot_server.py --agent $A --n_rollouts 10 --seeds $2 --horizon $H --robot_name Panda --save_stats_path $3/source.txt --device cuda > $4 2>&1 < /dev/null
echo "exit $? secs $(( $(date +%s)-s ))" >> $4
