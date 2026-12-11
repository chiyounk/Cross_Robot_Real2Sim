"""Path/runtime setup for running the repo benchmark pipeline on robosuite Lift/Can (Mirage targets).

Import order matters: the Mirage fork's robosuite 1.4.1 / robomimic must be imported from venv_mirage
before the repo's packages are appended (the repo .venv ships robosuite 1.5.2, which must not shadow it).
"""
import os
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ["HF_HUB_OFFLINE"] = "1"

import mujoco  # noqa: E402  (venv_mirage)
import robosuite  # noqa: E402  (Mirage fork, 1.4.1)
import robosuite.utils.transform_utils as T  # noqa: E402,F401
assert robosuite.__version__.startswith("1.4"), robosuite.__file__

REPO = Path("/mnt/data-hdd/chiyounk/repo_xr2s")
MATERIALS = REPO / "runs/vla_readiness_20261113"
for p in (MATERIALS / "deps", REPO / ".venv/lib/python3.10/site-packages"):
    if str(p) not in sys.path:
        sys.path.append(str(p))
for p in (REPO / "scripts", REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

B = Path("/mnt/data-hdd/chiyounk/xbench2")
TASKS = {
    "lift": dict(env_name="Lift", text="lift the red cube", horizon=300,
                 hdf5=B / "data/robomimic/lift/ph/low_dim_v141.hdf5", object_body="cube_main", object_prefix="cube"),
    "can": dict(env_name="PickPlaceCan", text="pick up the can and place it in the bin", horizon=500,
                hdf5=B / "data/robomimic/can/ph/low_dim_v141.hdf5", object_body="Can_main", object_prefix="Can"),
}


def source_checkpoint(task):
    return B / f"train/source_{task}/checkpoints/last/pretrained_model"
