#!/usr/bin/env bash
# Re-render robomimic Panda demos (states -> 256x256 agentview + wrist images) with the Mirage robosuite fork. Usage: render_robomimic.sh TASK
B=/mnt/data-hdd/chiyounk/xbench2
export PATH=$B/venv_mirage/bin:$PATH MUJOCO_GL=egl PYOPENGL_PLATFORM=egl PYTHONNOUSERSITE=1 TMPDIR=$B/tmp CUDA_VISIBLE_DEVICES=0
s=$(date +%s)
python3 $B/ext/mirage/robomimic/robomimic/scripts/dataset_states_to_obs.py --dataset $B/data/robomimic/$1/ph/low_dim_v141.hdf5 \
  --output_name image_256.hdf5 --camera_names agentview robot0_eye_in_hand --camera_height 256 --camera_width 256 \
  --done_mode 2 --exclude-next-obs --compress > $B/logs/render_$1.log 2>&1
echo "exit $? secs $(( $(date +%s)-s ))" >> $B/logs/render_$1.log
