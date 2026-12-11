"""xbench2: SmolVLA source policy with the robomimic RolloutPolicy interface used by the Mirage benchmark scripts.

Inputs match the fine-tuning data (code/robomimic_to_lerobot.py): one agentview image (upright, 256x256)
and 8D state = eef_pos + eef axis-angle + gripper_qpos. Output: 7D OSC delta action.
Loaded inside the Mirage venv with the repo's LeRobot deps appended at lowest import priority.
"""
import os
import sys

import numpy as np

MATERIALS = "/mnt/data-hdd/chiyounk/repo_xr2s/runs/vla_readiness_20261113"
REPO_SITE = "/mnt/data-hdd/chiyounk/repo_xr2s/.venv/lib/python3.10/site-packages"
for _p in (MATERIALS + "/deps", REPO_SITE):
    if _p not in sys.path:
        sys.path.append(_p)
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch  # noqa: E402

TASK_TEXT = {"Lift": "lift the red cube", "PickPlaceCan": "pick up the can and place it in the bin"}
TASK_DIR = {"Lift": "lift", "PickPlaceCan": "can"}


def quat2axisangle(q):
    q = np.asarray(q, np.float64).copy()
    q[3] = np.clip(q[3], -1.0, 1.0)
    den = np.sqrt(1.0 - q[3] * q[3])
    if np.isclose(den, 0.0):
        return np.zeros(3)
    return q[:3] * 2.0 * np.arccos(q[3]) / den


class SmolVLARollout:
    def __init__(self, env_name, root=None, n_action_steps=None, device="cuda", seed=918273):
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        root = root or os.environ["XB_VLA_ROOT"]
        sub = os.environ.get("XB_VLA_CKPT", "last")
        self.path = os.path.join(root, f"source_{TASK_DIR[env_name]}", "checkpoints", sub, "pretrained_model")
        self.task = TASK_TEXT[env_name]
        self.policy = SmolVLAPolicy.from_pretrained(self.path)
        self.policy.config.n_action_steps = int(n_action_steps or os.environ.get("XB_VLA_NACT", "5"))
        self.policy.to(device).eval()
        self.pre, self.post = make_pre_post_processors(self.policy.config, pretrained_path=self.path)
        self.device = device
        self.seed = seed
        self.episode = 0
        print(f"[xb_vla] loaded {self.path} task='{self.task}' n_action_steps={self.policy.config.n_action_steps}", flush=True)

    def start_episode(self):
        self.policy.reset()
        torch.manual_seed(self.seed + self.episode)
        self.episode += 1

    def __call__(self, ob, goal=None):
        img = np.asarray(ob["agentview_image"], np.float32)
        if img.ndim == 4:  # frame-stacked observations: use the latest frame
            img = img[-1]
        img = np.round(np.clip(img, 0.0, 1.0) * 255.0) / 255.0  # match uint8 storage of the training data
        state = np.concatenate([np.asarray(ob["robot0_eef_pos"]).reshape(-1)[-3:],
                                quat2axisangle(np.asarray(ob["robot0_eef_quat"]).reshape(-1)[-4:]),
                                np.asarray(ob["robot0_gripper_qpos"]).reshape(-1)[-2:]]).astype(np.float32)
        batch = {"observation.images.camera1": torch.from_numpy(img.astype(np.float32)),
                 "observation.state": torch.from_numpy(state), "task": self.task}
        batch = self.pre(batch)
        with torch.inference_mode():
            action = self.policy.select_action(batch)
        action = self.post(action)
        return action.reshape(-1).float().cpu().numpy()
