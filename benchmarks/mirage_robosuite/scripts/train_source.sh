#!/usr/bin/env bash
# Fine-tune single-camera SmolVLA (from smolvla_libero weights) on robomimic Panda demos. Usage: train_source.sh TASK STEPS
B=/mnt/data-hdd/chiyounk/xbench2; D=/mnt/data-hdd/chiyounk/repo_xr2s/runs/vla_readiness_20261113
export TMPDIR=$B/tmp HF_HOME=/mnt/data-hdd/chiyounk/vla_setup/hf HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1 PYTHONPATH=$D/deps CUDA_VISIBLE_DEVICES=0 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
cd $B/train
s=$(date +%s)
/mnt/data-hdd/chiyounk/repo_xr2s/.venv/bin/python -m lerobot.scripts.lerobot_train --policy.path=$B/models/smolvla_libero_1cam \
  --policy.freeze_vision_encoder=true --policy.train_expert_only=true \
  --dataset.repo_id=xbench2/robomimic_$1_panda --dataset.root=$B/data/lerobot/$1 --output_dir=$B/train/source_$1 \
  --steps=$2 --batch_size=32 --log_freq=200 --save_freq=5000 --eval_freq=0 --seed=1000 \
  --policy.push_to_hub=false --wandb.enable=false --num_workers=4 > $B/logs/train_source_$1.log 2>&1
echo "exit $? secs $(( $(date +%s)-s ))" >> $B/logs/train_source_$1.log
