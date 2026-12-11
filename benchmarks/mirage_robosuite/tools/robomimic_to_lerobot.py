"""Convert re-rendered robomimic Panda demos (image_256.hdf5) to a LeRobot v3.0 dataset for SmolVLA fine-tuning.

Matches the Mirage benchmark policies' inputs: one third-person camera (agentview) plus proprio.
State (8D, LIBERO/SmolVLA layout): eef_pos(3) + eef axis-angle(3) + gripper_qpos(2). Action: 7D OSC delta (as recorded).
Images are stored upright as robomimic's processed observations (same convention used at evaluation time).

Usage: python robomimic_to_lerobot.py TASK OUT_ROOT
"""
import sys
from pathlib import Path

import h5py
import numpy as np

MATERIALS = Path("/mnt/data-hdd/chiyounk/repo_xr2s/runs/vla_readiness_20261113")
sys.path.insert(0, str(MATERIALS / "deps"))
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402

TASKS = {
    "lift": "lift the red cube",
    "can": "pick up the can and place it in the bin",
}


def quat2axisangle(q):
    """robosuite convention: q = (x, y, z, w) -> axis * angle."""
    q = np.asarray(q, np.float64).copy()
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * np.arccos(q[3]) / den


def main(task, out_root):
    src = Path(f"/mnt/data-hdd/chiyounk/xbench2/data/robomimic/{task}/ph/image_256.hdf5")
    features = {
        "observation.images.camera1": {"dtype": "image", "shape": (256, 256, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (8,), "names": None},
        "action": {"dtype": "float32", "shape": (7,), "names": None},
    }
    ds = LeRobotDataset.create(repo_id=f"xbench2/robomimic_{task}_panda", fps=20, features=features,
                               root=Path(out_root) / task, robot_type="panda", use_videos=False,
                               image_writer_threads=8)
    with h5py.File(src, "r") as f:
        demos = sorted(f["data"].keys(), key=lambda k: int(k.split("_")[1]))
        for i, k in enumerate(demos):
            g = f["data"][k]
            obs = g["obs"]
            img = (np.clip(obs["agentview_image"][:], 0, 1) * 255).round().astype(np.uint8).transpose(0, 2, 3, 1)
            pos, quat, grip = obs["robot0_eef_pos"][:], obs["robot0_eef_quat"][:], obs["robot0_gripper_qpos"][:]
            act = g["actions"][:].astype(np.float32)
            for t in range(len(act)):
                state = np.concatenate([pos[t], quat2axisangle(quat[t]), grip[t]]).astype(np.float32)
                ds.add_frame({"observation.images.camera1": img[t], "observation.state": state,
                              "action": act[t], "task": TASKS[task]})
            ds.save_episode()
            if i % 20 == 0:
                print(f"{task}: {i + 1}/{len(demos)} episodes", flush=True)
    ds.finalize()
    print("done", ds.root, ds.meta.total_episodes, "episodes", ds.meta.total_frames, "frames")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
