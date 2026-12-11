"""Stage-3 label quality: open-loop execution of the supervised action labels on the target robot (physics, no policy).

For each of the 50 source demos the target scene is copied from source frame 0 (repo copy_scene + aperture), the target
TCP is placed at the source gripper-site pose by the repo IK, the controller is reset, and an action sequence is executed
open loop through the target OSC_POSE controller:
  legacy      : recorded Panda actions (what the repo's 'legacy' anchors supervise, without the first-step residual)
  lookahead_L : repo 'corrected' labels clip((p[t+L]-p[t])/.05), clip(rotvec(R[t+L]R[t]^T)/.5) with recorded gripper,
                for L = 2..5 (the repo picks L = clip(round(1/response_gain), 2, 5)); offset 0.
If a policy imitated its labels perfectly, open-loop success is what it would get from the matching start. Also records
TCP tracking of the source path, so over/under-shoot of each label type is visible.

  python label_replay.py --task lift --robot UR5e --out OUT.json [--demos 50]
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/data-hdd/chiyounk/xbench2/repo_adapter")
import xb_setup as S  # noqa: F401
import xb_adapter as A
import h5py
import mujoco
from scipy.spatial.transform import Rotation
import vla_pilot_processing as VP
from cross_robot_real2sim.benchmark import environment as E


def labels_for(group, sm, sd, kind):
    n = len(group["actions"]); acts = np.asarray(group["actions"], np.float32).copy()
    if kind == "legacy":
        return acts
    L = int(kind.split("_")[1]); P = []; R = []
    for t in range(n):
        p, r = VP.dataset_pose(group, sm, sd, t); P.append(p); R.append(r)
    P = np.asarray(P); R = np.asarray(R)
    for t in range(n):
        j = min(t + L, n - 1)
        acts[t, :3] = np.clip((P[j] - P[t]) / .05, -1, 1)
        acts[t, 3:6] = np.clip(Rotation.from_matrix(R[j] @ R[t].T).as_rotvec() / .5, -1, 1)
    return acts


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--task"); ap.add_argument("--robot"); ap.add_argument("--out")
    ap.add_argument("--demos", type=int, default=50); ap.add_argument("--extra", type=int, default=60)
    args = ap.parse_args()
    run = Path(f"/mnt/data-hdd/chiyounk/xbench2/xr2s_runs/{args.task}_{args.robot}_s0")
    A.configure_task(args.task, args.robot, run)
    cal = np.load(run / "shared/camera_calibration.npz")
    env = A.make_env(size=64); h = h5py.File(S.TASKS[args.task]["hdf5"])
    names = sorted(h["data"], key=lambda s: int(s.split("_")[-1]))[:args.demos]
    kinds = ["legacy", "lookahead_2", "lookahead_3", "lookahead_4", "lookahead_5"]
    rows = []
    for name in names:
        g = h["data"][name]; sm, sd = A.source_model(g); n = len(g["actions"])
        src = np.asarray([VP.dataset_pose(g, sm, sd, t)[0] for t in range(n)])
        for kind in kinds:
            acts = labels_for(g, sm, sd, kind)
            env.reset(); A.apply_calibration(env, cal); m, d = VP.raw_target(env)
            p0, r0 = VP.dataset_pose(g, sm, sd, 0); A.copy_scene(sm, sd, m, d)
            ik = A.ik(env, p0, r0, max_iterations=160)
            d.qvel[:] = 0; mujoco.mj_forward(m, d); E.reset_controller(env)
            obj = m.body(S.TASKS[args.task]["object_body"]).id; z0 = float(d.xpos[obj][2]); success = False; first = None
            tcp = []; zs = []
            hold = np.r_[np.zeros(6), acts[-1, 6]]
            for t in range(n + args.extra):  # after the labels end: hold still with the last gripper command
                env.step(acts[t] if t < n else hold)
                m, d = VP.raw_target(env)
                tcp.append(d.site_xpos[env.robots[0].eef_site_id].copy()); zs.append(float(d.xpos[obj][2]))
                if A.check_success(env):
                    success = True; first = t; break
            tcp = np.asarray(tcp); k = min(len(tcp), n); ref = src[np.minimum(np.arange(k) + 1, n - 1)]  # pose after action t
            rows.append(dict(task=args.task, robot=args.robot, demo=name, kind=kind, steps=n, ik_feasible=bool(ik["feasible"]),
                             ik_position_error_m=float(ik["position_error_m"]), success=success, success_step=first,
                             initial_object_z=z0, max_object_z=float(max(zs)), final_object_z=float(zs[-1]), table_z=float(getattr(env.model.mujoco_arena, "table_offset", [0, 0, float("nan")])[2]),
                             mean_tcp_path_error_m=float(np.mean(np.linalg.norm(tcp[:k] - ref, axis=1))),
                             final_tcp_path_error_m=float(np.linalg.norm(tcp[k - 1] - ref[k - 1]))))
            print(json.dumps(rows[-1]), flush=True)
    Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
