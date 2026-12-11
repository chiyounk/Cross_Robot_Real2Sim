"""Diagnostic (not part of any benchmark run): pretrained source policy on a target robot from controlled starts.

python diag_start.py TASK ROBOT RUN_DIR N VARIANT
VARIANT: calib (as banked) | open (calibrated arm, gripper fully open) | default (robosuite default arm pose) |
         calibZ+d (calibrated, then TCP moved by d metres in z via IK)
"""
import sys
import json
import tempfile
from pathlib import Path

import numpy as np
import xb_setup as S  # noqa: F401
import xb_adapter as A
import vla_pilot_processing as VP
from cross_robot_real2sim.benchmark import core as C, environment as E

task, robot, run, n, variant = sys.argv[1], sys.argv[2], Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
A.configure_task(task, robot, run)
config = json.loads((run / "config.json").read_text())
bank = A.Bank(run, "evaluation")
model = A.load_model(False); contract = A.InputContract(model)
ledger = C.Ledger(Path(tempfile.mkdtemp(dir="/mnt/data-hdd/chiyounk/xbench2/tmp")) / "l.jsonl")
default_q = None
restore = bank.restore


def patched(env, index):
    row = restore(env, index)
    m, d = VP.raw_target(env); r = env.robots[0]
    if variant == "open":
        d.qpos[r._ref_gripper_joint_pos_indexes] = A.CTX["gripper"]["qpos"][-1]
    elif variant == "default":
        d.qpos[r._ref_joint_pos_indexes] = r.init_qpos
    elif variant.startswith("calibZ"):
        dz = float(variant[6:]); p = d.site_xpos[r.eef_site_id].copy(); R = d.site_xmat[r.eef_site_id].reshape(3, 3).copy()
        VP.ik(env, p + np.array([0, 0, dz]), R, max_iterations=200)
    d.qvel[:] = 0; import mujoco; mujoco.mj_forward(m, d); E.reset_controller(env)
    return row


bank.restore = patched
out = []
for i in range(n):
    res, _, _ = A.rollout(None, bank, i, model, contract, ledger, "diag", 0, "diag", config, "evaluation",
                          Path(tempfile.mkdtemp(dir="/mnt/data-hdd/chiyounk/xbench2/tmp")))
    out.append(res["success"])
print(robot, task, variant, f"{sum(out)}/{len(out)}", "".join("S" if x else "." for x in out), flush=True)
