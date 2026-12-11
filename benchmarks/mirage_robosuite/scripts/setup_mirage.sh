#!/usr/bin/env bash
# Mirage benchmark runtime (official repo + its robosuite/robomimic/mimicgen forks), on the data disk.
set -euxo pipefail
B=/mnt/data-hdd/chiyounk/xbench2
E=$B/ext/mirage
export PIP_CACHE_DIR=/mnt/data-hdd/chiyounk/xbench/cache/pip TMPDIR=$B/tmp PYTHONNOUSERSITE=1
mkdir -p $TMPDIR
cd $B
[ -x venv_mirage/bin/python ] || python3 -m venv --without-pip venv_mirage
if ! venv_mirage/bin/python -m pip --version >/dev/null 2>&1; then
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o $TMPDIR/get-pip.py; venv_mirage/bin/python $TMPDIR/get-pip.py
fi
P=venv_mirage/bin/python
$P -m pip install 'torch==2.6.0' 'torchvision==0.21.0' --index-url https://download.pytorch.org/whl/cu124
$P -m pip install 'numpy==1.26.4' 'mujoco==2.3.2' 'numba==0.61.2' scipy Pillow opencv-python-headless termcolor h5py psutil tqdm \
   tensorboard tensorboardX imageio imageio-ffmpeg matplotlib pyyaml prettytable scikit-learn gdown chardet
$P -m pip install 'egl_probe>=1.0.1' || echo EGL_PROBE_SKIPPED
$P -m pip install --no-deps -e $E/robosuite -e $E/robomimic -e $E/mimicgen_environments -e $E/mirage
$P -m pip freeze > $B/logs_freeze_mirage.txt
MUJOCO_GL=egl PYOPENGL_PLATFORM=egl $P -c "import robosuite, robomimic, mimicgen_envs, mirage, mujoco; print('IMPORT_OK', robosuite.__version__, mujoco.__version__)"
echo MIRAGE_SETUP_DONE
