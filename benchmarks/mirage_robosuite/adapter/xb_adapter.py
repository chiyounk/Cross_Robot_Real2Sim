"""Run the repo's own benchmark pipeline (cross_robot_real2sim.benchmark) on robosuite Lift / PickPlaceCan
with Mirage's target robots (UR5e, Kinova3; default Robotiq85 gripper) and the Panda SmolVLA source policy.

What is reused unchanged from the repo (imported, not copied):
  experiment.adapt (method loop, feedback, combine, checkpoint records), learning.train (LoRA r8/a16, AdamW 1e-4, bs4),
  evaluation.evaluate, core (METHODS, Ledger, validate), data.SourcePool.{inspect,initial,generate} (static source->target
  IK + render + lookahead relabel + masks), vla_feedback_processing._optimize_offset/_blend, vla_feedback_rollouts.diagnose /
  _aggregate / _contact_measurement, vla_pilot_processing.{ik,copy_scene,canonical_state,unintended_contacts,restore,
  dataset_pose,camera_calibration}.

What is adapted (task/embodiment integration, documented in ADAPTATION.md):
  * env factory: robosuite 1.4.1 Mirage fork with the dataset env_meta (OSC_POSE 20 Hz), robots=[target];
  * source pool: robomimic Panda PH demos (first 50), XML via env.edit_model_xml;
  * task features: manipulated object (cube / can) replaces the plate; 3-D object motion (lift/transport are non-planar);
  * goal: Lift = 4 cm above table (native success threshold) over the initial cube xy; Can = target bin centre;
  * InputContract: task text, normalizer of the Panda source checkpoint, single agentview camera, vertical flip
    (robomimic convention) instead of LIBERO's 180-degree rotation;
  * gripper aperture retargeting for static renders (source pad gap -> target Robotiq85 joint configuration);
  * mj_geomDistance shim for MuJoCo 2.3.2 (contact-margin based), the physics version used by the Mirage runs.
"""
from __future__ import annotations
from collections import deque
import gzip
import json
import os
import time
from pathlib import Path

import numpy as np
import xb_setup as S  # must be first: fixes import order (robosuite 1.4.1 before repo packages)
import h5py
import mujoco
import robosuite

import vla_pilot_processing as VP
import vla_feedback_processing as FP
import vla_feedback_rollouts as FR
import vla_pilot_learning as PL
from cross_robot_real2sim.benchmark import core as C, data as D, environment as E, experiment as X, learning as L, evaluation as V

CTX = dict(task=None, robot=None, run=None, gripper=None, rollout_env=None, current_method=None, current_seed=0, current_index=0)

# ----------------------------------------------------------------------------------------------- xbench analysis variants
# NOT repo methods (2026-12-09 stage analysis). Registered so the repo's own experiment.adapt loop runs them unchanged;
# their only difference is applied inside SourcePool.retrieve_geometry below (see ADAPTATION.md, "Analysis variants").
#   random_add     : same branch as selection_only (legacy labels, inspect feasibility) but unused sources in random order
#                    -> separates "failure-guided retrieval" from "just more source data".
#   our_full_gated : our_full, but a successful adaptation rollout adds no new source data (scheduled updates still run
#                    on the existing data) -> tests whether late-K degradation comes from feedback after success.
XB_VARIANTS = {
    "random_add": C.Method("random_add", "xbench control: random unused source + LoRA (legacy labels)",
                           feedback="selection", fidelity="xbench_control"),
    "our_full_gated": C.Method("our_full_gated", "xbench variant: our_full without feedback after a successful rollout",
                               feedback="full", fidelity="xbench_variant"),
}
for _name, _method in XB_VARIANTS.items():
    C.METHODS.setdefault(_name, _method)


# ----------------------------------------------------------------------------------------------- MuJoCo 2.3.2 shim
_scratch = {}


def geom_distance(model, data, geom1, geom2, distmax, fromto=None):
    """Signed distance between two geoms (<= distmax), like mujoco.mj_geomDistance (MuJoCo>=3.2).

    Uses a scratch MjData and temporarily raised margins of the two geoms; contact `dist` is the signed distance.
    """
    key = id(model)
    if key not in _scratch or _scratch[key][0] is not model:
        _scratch[key] = (model, mujoco.MjData(model))
    scratch = _scratch[key][1]
    scratch.qpos[:] = data.qpos; scratch.qvel[:] = 0
    m1, m2 = model.geom_margin[geom1], model.geom_margin[geom2]
    g1, g2 = model.geom_gap[geom1], model.geom_gap[geom2]
    model.geom_margin[geom1] = model.geom_margin[geom2] = distmax
    model.geom_gap[geom1] = model.geom_gap[geom2] = 0
    try:
        mujoco.mj_fwdPosition(model, scratch)
        best = distmax; points = np.zeros(6)
        for c in scratch.contact[:scratch.ncon]:
            if {int(c.geom1), int(c.geom2)} == {int(geom1), int(geom2)} and c.dist < best:
                n = np.asarray(c.frame[:3]) if int(c.geom1) == int(geom1) else -np.asarray(c.frame[:3])
                best = float(c.dist); points = np.r_[c.pos - n * c.dist / 2, c.pos + n * c.dist / 2]
    finally:
        model.geom_margin[geom1], model.geom_margin[geom2] = m1, m2
        model.geom_gap[geom1], model.geom_gap[geom2] = g1, g2
    if fromto is not None:
        fromto[:] = points
    return best


if not hasattr(mujoco, "mj_geomDistance"):
    mujoco.mj_geomDistance = geom_distance


# ----------------------------------------------------------------------------------------------- environment
def env_meta(task):
    with h5py.File(S.TASKS[task]["hdf5"]) as h:
        return json.loads(h["data"].attrs["env_args"])


def make_env(task=None, robot=None, size=256):
    task = task or CTX["task"]; robot = robot or CTX["robot"]
    meta = env_meta(task); kw = dict(meta["env_kwargs"])
    kw.update(robots=[robot], has_renderer=False, has_offscreen_renderer=True, use_camera_obs=False,
              camera_names=["agentview", "robot0_eye_in_hand"], camera_heights=size, camera_widths=size, ignore_done=True)
    env = robosuite.make(meta["env_name"], **kw)
    env.reset()
    return env


def render_agentview(env, size=256):
    """Raw sim.render (OpenGL rows); InputContract applies the training orientation, as in the repo."""
    return env.sim.render(width=size, height=size, camera_name="agentview")


def object_geoms(model):
    prefix = S.TASKS[CTX["task"]]["object_prefix"] + "_"
    ids = [i for i in range(model.ngeom) if (model.geom(i).name or "").startswith(prefix)
           and (model.geom_contype[i] or model.geom_conaffinity[i])]
    if not ids:
        raise ValueError("No object collision geometry")
    return ids


def goal_point(env, initial_object):
    if CTX["task"] == "lift":
        table = float(env.model.mujoco_arena.table_offset[2])
        return np.array([initial_object[0], initial_object[1], table + 0.04 + 0.01])  # native success: z > table + 4 cm
    target = np.asarray(env.target_bin_placements[env.object_to_id["can"]], float).copy()
    target[2] = float(env.bin2_pos[2]) + 0.05  # inside the bin volume used by not_in_bin()
    return target


def check_success(env):
    return bool(env._check_success())


# ----------------------------------------------------------------------------------------------- gripper aperture
def pad_ids(model, gripper):
    return [model.geom(gripper.important_geoms[k][0]).id for k in ("left_fingerpad", "right_fingerpad")]


def _box_gap(model, data, pads):
    """Inner-surface gap between two box finger pads along their centre line."""
    c = data.geom_xpos[pads]; direction = c[1] - c[0]; dist = float(np.linalg.norm(direction)); direction /= max(dist, 1e-9)
    half = 0.
    for g in pads:
        r = data.geom_xmat[g].reshape(3, 3); local = np.abs(r.T @ direction); axis = int(np.argmax(local))
        half += float(model.geom_size[g][axis])
    return dist - half


def source_pad_ids(model):
    return [model.geom(n).id for n in ("gripper0_finger1_pad_collision", "gripper0_finger2_pad_collision")]


def calibrate_gripper(env, path):
    """Static kinematic table of the target gripper: joint configuration vs pad gap (scratch env, not a task rollout)."""
    env.reset(); r = env.robots[0]; qidx = np.asarray(r._ref_gripper_joint_pos_indexes)
    rows = []
    for action, steps in ((-1., 15), (1., 40)):
        for _ in range(steps):
            m, d = VP.raw_target(env)
            env.step(np.r_[np.zeros(6), action])
            m, d = VP.raw_target(env)
            rows.append((d.qpos[qidx].copy(), _box_gap(m, d, pad_ids(m, r.gripper))))
    q = np.stack([x[0] for x in rows]); gap = np.array([x[1] for x in rows]); order = np.argsort(gap)
    np.savez_compressed(path, qpos=q[order], gap=gap[order], qidx=qidx)
    return dict(qpos=q[order], gap=gap[order], qidx=qidx)


def set_target_aperture(target_m, target_d, gap):
    g = CTX["gripper"]
    if g is None:
        return
    i = int(np.argmin(np.abs(g["gap"] - gap)))
    target_d.qpos[g["qidx"]] = g["qpos"][i]


_repo_copy_scene = VP.copy_scene


def copy_scene(source_m, source_d, target_m, target_d):
    """Repo copy_scene plus gripper aperture retargeting (source pad gap -> nearest target gripper configuration)."""
    _repo_copy_scene(source_m, source_d, target_m, target_d)
    if CTX["gripper"] is not None:
        set_target_aperture(target_m, target_d, _box_gap(source_m, source_d, source_pad_ids(source_m)))
        target_d.qvel[:] = 0; mujoco.mj_forward(target_m, target_d)


_repo_ik = VP.ik


def ik(env, position, orientation, max_iterations=50):
    """Repo damped-least-squares IK. Continuous (unlimited) joints, whose MuJoCo jnt_range is the placeholder (0,0),
    get +-2*pi bounds (as UR5e's joints) for the duration of the solve; limited joints are untouched."""
    m, _ = VP.raw_target(env); j = np.asarray(env.robots[0]._ref_joint_indexes); free = j[m.jnt_limited[j] == 0]
    if not len(free):
        return _repo_ik(env, position, orientation, max_iterations)
    saved = m.jnt_range[free].copy(); m.jnt_range[free] = [-2 * np.pi, 2 * np.pi]
    try:
        return _repo_ik(env, position, orientation, max_iterations)
    finally:
        m.jnt_range[free] = saved


def source_model(group):
    """Source Panda model from the robomimic demo XML (assets resolved by robosuite 1.4.1's edit_model_xml)."""
    env = CTX["xml_env"]
    model = mujoco.MjModel.from_xml_string(env.edit_model_xml(group.attrs["model_file"]))
    return model, mujoco.MjData(model)


# ----------------------------------------------------------------------------------------------- source features
def task_features(group):
    """Repo _features with the manipulated object in place of the plate; 3-D motion (lift/transport are non-planar)."""
    n = len(group["actions"]); obj = np.asarray(group["obs/object"][:, :3]); eef = np.asarray(group["obs/robot0_eef_pos"])
    speed = np.linalg.norm(np.diff(obj, axis=0, prepend=obj[:1]), axis=1)
    moving = np.flatnonzero(speed > 3e-4)
    lo = max(0, int(moving[0]) - 8) if len(moving) else n // 3
    hi = min(n - 1, int(moving[-1]) + 5) if len(moving) else 2 * n // 3
    delta = obj[-1] - obj[0]; direction = delta / max(np.linalg.norm(delta), 1e-8)
    approach = eef[lo] - obj[lo]
    return dict(steps=n, plate=obj, eef=eef, lo=lo, hi=hi, direction=direction, displacement=float(np.linalg.norm(delta)),
                approach=approach, contact_window_steps=hi - lo + 1, initial_plate_xyz=obj[0].tolist())


# ----------------------------------------------------------------------------------------------- calibration / banks
def calibrate(env, path):
    """Repo environment.calibrate: matched TCP pose of demo_5 frame 0 -> state rotation offset and camera copy."""
    m, d = VP.raw_target(env)
    with h5py.File(S.TASKS[CTX["task"]]["hdf5"]) as h:
        g = h["data/demo_5"]; sm, sd = VP.source_model(g); p, r = VP.dataset_pose(g, sm, sd, 0); VP.copy_scene(sm, sd, m, d)
        result = VP.ik(env, p, r, max_iterations=160)
        if not result["feasible"]:
            raise RuntimeError(f"Shared initial TCP infeasible for {CTX['robot']}: {result}")
        VP.camera_calibration(env, sm, sd)
    values = dict(positions=m.cam_pos.copy(), quaternions=m.cam_quat.copy(), fovy=m.cam_fovy.copy(),
                  state_rotation_offset=env._pilot_state_rotation_offset.copy(),
                  robot_qpos=d.qpos[env.robots[0]._ref_joint_pos_indexes].copy(),
                  gripper_qpos=d.qpos[env.robots[0]._ref_gripper_joint_pos_indexes].copy())
    np.savez_compressed(path, **values)
    return values


def apply_calibration(env, cal, robot_pose=True):
    m, d = VP.raw_target(env)
    m.cam_pos[:] = cal["positions"]; m.cam_quat[:] = cal["quaternions"]; m.cam_fovy[:] = cal["fovy"]
    env._pilot_state_rotation_offset = np.asarray(cal["state_rotation_offset"]).copy()
    if robot_pose:
        d.qpos[env.robots[0]._ref_joint_pos_indexes] = cal["robot_qpos"]
        d.qpos[env.robots[0]._ref_gripper_joint_pos_indexes] = cal["gripper_qpos"]
        d.qvel[:] = 0; d.qacc[:] = 0
    mujoco.mj_forward(m, d)


def make_banks(run, config):
    """Native robosuite object placement (same distribution as the Mirage evaluation), stored as (model XML, flattened state).

    As in the repo's make_banks (apply_calibration after reset), the target arm starts at the calibrated shared initial TCP
    (IK of source demo_5 frame 0), not at robosuite's default joint configuration. Mirage likewise drives the target to the
    source's initial pose before the episode.
    """
    run = Path(run); folder = run / "states"; folder.mkdir(parents=True, exist_ok=True)
    env = make_env()
    try:
        cal = calibrate(env, run / "shared/camera_calibration.npz")
        signatures = set(); bank_meta = {}
        for role, number, offset in [("adaptation", config["adaptation_states"], 0), ("evaluation", config["evaluation_states"], 100000), ("development", 0, 200000)]:
            rows = []; xmls = []; states = []; rejections = []; attempt = 0
            while len(rows) < number and attempt < max(number * 20, 20):
                seed = config["state_seed"] + offset + attempt; attempt += 1
                np.random.seed(seed); env.reset(); apply_calibration(env, cal)
                m, d = VP.raw_target(env); obj = d.xpos[m.body(S.TASKS[CTX["task"]]["object_body"]).id].copy()
                xml = env.sim.model.get_xml(); state = env.sim.get_state().flatten()
                signature = C.object_hash(dict(state=np.round(state, 10).tolist(), xml=C.object_hash(xml)))
                reason = None
                if signature in signatures: reason = "duplicate_full_state"
                elif check_success(env): reason = "already_successful"
                elif VP.unintended_contacts(env): reason = "static_robot_environment_penetration"
                elif not np.isfinite(state).all(): reason = "nonfinite_state"
                if reason:
                    rejections.append(dict(seed=seed, reason=reason)); continue
                signatures.add(signature)
                rows.append(dict(id=f"{role}_{len(rows):04d}", role=role, simulator_seed=seed, index=len(rows), signature=signature,
                                 plate_xy=obj[:2].tolist(), object_xyz=obj.tolist(),
                                 initial_canonical_state=VP.canonical_state(env).tolist(), validation="static_native_reset_valid", physics_steps=0))
                xmls.append(xml); states.append(state)
            if len(rows) != number:
                raise RuntimeError(f"Only {len(rows)}/{number} valid {role} starts")
            if number:
                np.savez_compressed(folder / f"{role}.npz", state=np.stack(states), xml=np.array(xmls))
            meta = dict(role=role, count=len(rows), states=rows, rejections=rejections, physics_steps_used_for_validation=0,
                        distribution=f"Native robosuite {S.TASKS[CTX['task']]['env_name']} placement sampler (same as Mirage evaluation resets)")
            C.dump(folder / f"{role}.json", meta); bank_meta[role] = meta
        C.dump(folder / "manifest.json", dict(counts={k: v["count"] for k, v in bank_meta.items()},
               files={f.name: C.digest(f) for f in sorted(folder.glob("*")) if f.name != "manifest.json"}))
        return bank_meta
    finally:
        env.close()


class Bank(E.Bank):
    def __init__(self, run, role):
        if role not in ("adaptation", "evaluation", "development"):
            raise ValueError(role)
        self.run = Path(run); self.role = role; self.meta = json.loads((self.run / f"states/{role}.json").read_text())
        self.data = np.load(self.run / f"states/{role}.npz") if self.meta["count"] else None
        self.cal = np.load(self.run / "shared/camera_calibration.npz")

    def restore(self, env, index):
        row = self.meta["states"][index]
        env.reset_from_xml_string(str(self.data["xml"][index])); env.sim.reset()
        env.sim.set_state_from_flattened(self.data["state"][index]); env.sim.forward()
        apply_calibration(env, self.cal, robot_pose=False); E.reset_controller(env)
        if check_success(env):
            raise RuntimeError("Sealed start unexpectedly satisfies goal")
        np.testing.assert_allclose(VP.canonical_state(env), row["initial_canonical_state"], atol=1e-5)
        return row


# ----------------------------------------------------------------------------------------------- contacts / rollout
def contact_ids(env):
    model, _ = VP.raw_target(env)
    obj = set(object_geoms(model))
    gripper = {i for i in range(model.ngeom) if (model.geom(i).name or "").startswith("gripper0_")
               and (model.geom_contype[i] or model.geom_conaffinity[i])}
    return obj, gripper, pad_ids(model, env.robots[0].gripper)


FR._contact_ids = contact_ids
FP._plate_geoms = object_geoms


def rollout_env():
    if CTX["rollout_env"] is None:
        CTX["rollout_env"] = make_env()
    return CTX["rollout_env"]


def rollout(env, bank, index, policy, contract, ledger, method, seed, checkpoint, config, role, path,
            budget_cap=None, encoder=None, record=False):
    """Repo environment.rollout with the task object/goal in place of plate/stove (all B env.step calls live here)."""
    if bank.role != role:
        raise ValueError("State-bank role mismatch")
    import torch
    CTX.update(current_method=method, current_seed=int(seed), current_index=int(index))
    env = rollout_env()  # dedicated physics env; the pool's static env is never stepped
    path = Path(path); path.mkdir(parents=True, exist_ok=True)
    startrow = bank.restore(env, index); torch.manual_seed(918273 + seed * 10000 + index)
    policy.reset(); m, d = VP.raw_target(env); r = env.robots[0]; obj = m.body(S.TASKS[CTX["task"]]["object_body"]).id
    initial_object = d.xpos[obj].copy(); goal = goal_point(env, initial_object)
    initial_state = VP.canonical_state(env).tolist(); ids = contact_ids(env)
    qids = np.asarray(r._ref_joint_pos_indexes); lo, hi = m.jnt_range[np.asarray(r._ref_joint_indexes)].T
    limited = m.jnt_limited[np.asarray(r._ref_joint_indexes)].astype(bool)  # Kinova3 continuous joints carry range (0,0)
    queue = deque(); trace = []; feature_rows = []; hold = 0; ever = False; episode = None; error = None; collisions = 0
    wall = time.monotonic(); frames = []; physical_steps = 0; inference_cuda_s = 0.
    torch.cuda.reset_peak_memory_stats()
    try:
        for step in range(config["horizon"]):
            m, d = VP.raw_target(env)
            if not queue:
                image = render_agentview(env)[None]
                state = VP.canonical_state(env); batch = contract.batch(image[None], state[None])
                begin = torch.cuda.Event(enable_timing=True); end = torch.cuda.Event(enable_timing=True); begin.record()
                with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                    chunk = policy.predict_action_chunk(batch)
                decoded = contract.decode(chunk)[0]
                queue.extend(decoded[:5])
                if encoder is not None:
                    feature_rows.append(dict(step=step, feature=encoder(image, state).tolist()))
                end.record(); end.synchronize(); inference_cuda_s += begin.elapsed_time(end) / 1000
                if record and step % 10 == 0:
                    frames.append(image[0][::-1])
            action = np.clip(np.asarray(queue.popleft()), -1, 1)
            if not np.isfinite(action).all():
                raise RuntimeError("Nonfinite policy action")
            if episode is None:
                episode = ledger.begin(role, method, seed, startrow["id"], checkpoint, budget_cap)
            previous = d.xpos[obj].copy(); physical_steps += 1; env.step(action)
            m, d = VP.raw_target(env)
            success = check_success(env); ever |= success; hold = hold + 1 if success else 0
            p = d.xpos[obj].copy(); eef = VP.canonical_state(env)
            direction = goal - p; den = np.linalg.norm(action[:3]) * np.linalg.norm(direction)
            command = np.linalg.norm(action[:3]) * .05
            margin = float(np.min(np.minimum(d.qpos[qids] - lo, hi - d.qpos[qids])[limited])) if limited.any() else 10.
            c = VP.unintended_contacts(env); collisions += c > 0
            row = dict(step=step, time_s=(step + 1) / 20, eef_xyz=eef[:3].tolist(), plate_xyz=p.tolist(), goal_xyz=goal.tolist(),
                       action=action.tolist(), goal_error_m=float(np.linalg.norm(direction)), native_success=success,
                       push_direction_alignment=float(action[:3] @ direction / den) if den > 1e-6 else None,
                       plate_response_gain=float(np.linalg.norm(p - previous) / command) if command > 1e-4 else None,
                       eef_tracking_error_m=float(np.linalg.norm(r.controller.goal_pos - d.site_xpos[r.eef_site_id])),
                       joint_limit_margin_rad=margin, joint_limit_violation=margin < 0, arm_collision_count=int(c),
                       gripper=eef[6:8].tolist(),
                       **FR._contact_measurement(env, ids))
            trace.append(row)
            if hold >= config["success_hold_steps"]:
                break
    except Exception as exc:
        import traceback
        error = repr(exc); (path / "error.txt").write_text(traceback.format_exc())
    m, d = VP.raw_target(env)
    aggregate = FR._aggregate(trace, initial_object) if trace else {}
    final = d.xpos[obj].copy()
    result = dict(role=role, method=method, training_seed=seed, checkpoint=checkpoint, state_id=startrow["id"], state_signature=startrow["signature"],
                  simulator_seed=startrow["simulator_seed"], episode_id=episode, physical_rollout_count=int(episode is not None), steps=len(trace),
                  success=bool(hold >= config["success_hold_steps"] and error is None), ever_success=ever, stable_success_steps=hold,
                  native_success_at_final=check_success(env), goal_error_m=float(np.linalg.norm(goal - final)),
                  initial_plate_position=initial_object.tolist(), initial_canonical_state=initial_state,
                  plate_displacement_m=float(np.linalg.norm(final - initial_object)),
                  remaining_goal_vector_xy=(goal[:2] - final[:2]).tolist(), remaining_goal_vector_xyz=(goal - final).tolist(),
                  arm_collision_steps=int(collisions),
                  mean_eef_tracking_error_m=float(np.mean([x["eef_tracking_error_m"] for x in trace])) if trace else None,
                  joint_limit_violation_steps=sum(x["joint_limit_violation"] for x in trace),
                  minimum_joint_limit_margin_rad=min((x["joint_limit_margin_rad"] for x in trace), default=None),
                  training_usage="diagnostic_only_no_B_action_targets" if role == "adaptation" else "sealed_final_evaluation_never_feedback",
                  wall_seconds=time.monotonic() - wall, attempted_physical_steps=physical_steps,
                  inference_cuda_elapsed_seconds=inference_cuda_s, peak_torch_allocated_bytes=torch.cuda.max_memory_allocated(),
                  error=error, task=CTX["task"], robot=CTX["robot"], **aggregate)
    if episode:
        ledger.end(episode, physical_steps=physical_steps, success=result["success"], error=error)
    C.dump(path / "result.json", result)
    if role == "adaptation":  # evaluation traces are not needed by any method; keep them out to save disk
        C.dump(path / "trace.json", dict(role=role, steps=trace, query_features=feature_rows, actions_are_not_supervised_targets=True))
    elif os.environ.get("XB_EVAL_TRACE"):  # analysis only: per-step evaluation trace, never read by any method
        with gzip.open(path / "trace.json.gz", "wt") as f:
            json.dump(dict(role=role, steps=trace), f)
    if frames:
        np.savez_compressed(path / "frames.npz", frames=np.stack(frames))
    return result, trace, feature_rows


_repo_diagnose = FR.diagnose


def diagnose(rows):
    """Repo diagnose, plus the mean 3-D remaining goal vector used by geometry retrieval for non-planar tasks."""
    value = _repo_diagnose(rows)
    failed = [r for r in rows if not r["success"]] or rows
    value["mean_remaining_goal_vector_xyz"] = np.mean([r["remaining_goal_vector_xyz"] for r in failed], axis=0).tolist()
    return value


FR.diagnose = diagnose


# ----------------------------------------------------------------------------------------------- source pool
class SourcePool(D.SourcePool):
    def __init__(self, run):
        self.run = Path(run); self.dataset = S.TASKS[CTX["task"]]["hdf5"]; self.h = h5py.File(self.dataset)
        self.env = make_env()
        self.cal = np.load(self.run / "shared/camera_calibration.npz"); apply_calibration(self.env, self.cal)
        self.default = self.data.qpos.copy()
        self.names = sorted(self.h["data"], key=lambda s: int(s.split("_")[-1]))[:50]
        assert len(self.names) == 50 and all(float(self.h["data"][n]["rewards"][-1]) > 0 for n in self.names)
        self.metadata = json.loads((self.run / "shared/source_pool.json").read_text()) if (self.run / "shared/source_pool.json").exists() else None

    # robosuite rebuilds MjSim on reset: always address the live model/data
    @property
    def model(self):
        return VP.raw_target(self.env)[0]

    @property
    def data(self):
        return VP.raw_target(self.env)[1]

    def retrieve_geometry(self, diagnostic, used, count):
        """Repo ranking rule (2*alignment + 3*displacement + 2*rear + .002*window - .001*steps) on 3-D object motion."""
        direction = np.asarray(diagnostic["mean_remaining_goal_vector_xyz"], float); direction /= max(np.linalg.norm(direction), 1e-9)
        ranked = []
        for name in self.names:
            if name in used:
                continue
            f = task_features(self.h["data"][name]); alignment = float(f["direction"] @ direction); rear = float(-f["approach"] @ direction)
            value = 2 * alignment + 3 * f["displacement"] + 2 * rear + .002 * f["contact_window_steps"] - .001 * f["steps"]
            ranked.append(dict(demo_id=name, score=value, start=max(0, f["lo"] - 12), end=min(f["steps"], f["hi"] + 11)))
        ranked.sort(key=lambda r: (-r["score"], r["demo_id"]))
        method = CTX.get("current_method")
        if method == "our_full_gated" and diagnostic.get("failed_episodes", 1) == 0:
            diagnostic["xb_variant"] = "gated: successful adaptation rollout, no new source data"
            return []
        if method == "random_add":
            rng = np.random.default_rng(1_000_003 + 1000 * CTX["current_seed"] + CTX["current_index"])
            ranked = [dict(ranked[i], random_rank=j) for j, i in enumerate(rng.permutation(len(ranked)))]
            diagnostic["xb_variant"] = "random_add: unused sources in seeded random order"
        return ranked

    def offset(self, group, diagnostic, index):
        """Repo bounded static contact-offset search (same candidates/objective/160-iteration IK cap).

        Planar along/across candidates need a planar direction: when the remaining goal motion has < 5 mm horizontal
        component (Lift), they collapse to zero and only the vertical and measured gap-vector candidates remain.
        """
        from vla_feedback_processing import _optimize_offset
        native = FP.ik

        def capped_ik(env, p, r, max_iterations=50):
            return VP.ik(env, p, r, max_iterations=max(160, max_iterations))
        FP.ik = capped_ik
        try:
            f = task_features(group); direction = np.asarray(diagnostic["mean_remaining_goal_vector_xy"], float)
            direction = direction / np.linalg.norm(direction) if np.linalg.norm(direction) >= .005 else np.zeros(2)
            self.data.qpos[:] = self.default
            best, trials = _optimize_offset(self.env, group, f, index, direction, diagnostic["contact_fraction"], diagnostic)
            okay = best["max_ik_error_m"] < .015 and best["max_orientation_error_rad"] < .15 and not best["arm_collisions"]
            return np.asarray(best["offset_m"]), dict(chosen=best, trials=trials, feasible=bool(okay))
        finally:
            FP.ik = native


# ----------------------------------------------------------------------------------------------- policy contract
def load_model(adapter=False, adapter_path=None):
    """Repo vla_pilot_learning.load_model with the Panda-finetuned single-camera source checkpoint."""
    import torch
    from safetensors.torch import load_file
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    torch.set_num_threads(2)
    ckpt = S.source_checkpoint(CTX["task"])
    config = PreTrainedConfig.from_pretrained(ckpt)
    config.vlm_model_name = str(S.MATERIALS / "backbone"); config.load_vlm_weights = False; config.device = "cpu"
    config.train_expert_only = True; config.freeze_vision_encoder = True; config.train_state_proj = False
    config.n_action_steps = 5; config.num_steps = 10
    model = SmolVLAPolicy(config)
    base = load_file(str(ckpt / "model.safetensors")); model.load_state_dict(base, strict=True); del base
    model.requires_grad_(False)
    if adapter:
        from peft import LoraConfig, inject_adapter_in_model
        cfg = LoraConfig(r=8, lora_alpha=16, target_modules=r".*(?:lm_expert\..*\.(?:q_proj|v_proj)|action_in_proj|action_out_proj)",
                         lora_dropout=0, bias="none")
        model = inject_adapter_in_model(cfg, model)
        if adapter_path:
            weights = load_file(str(adapter_path)); actual = model.state_dict()
            if not weights or any(k not in actual or "lora_" not in k for k in weights):
                raise ValueError("Invalid LoRA-only checkpoint")
            actual.update(weights); model.load_state_dict(actual, strict=True)
    model.to(device="cuda", dtype=torch.bfloat16); model.eval()
    return model


class InputContract:
    """Repo InputContract: saved source normalizer, tokenised task text (+newline, max 48); one camera, robomimic orientation.

    images: (n, cams, H, W, 3) uint8 raw sim.render rows (as stored by the repo's generate()); camera 0 = agentview.
    The source policy was trained on robomimic images = vertical flip of sim.render (verified pixel-exact), so the
    repo's 180-degree LIBERO rotation becomes a vertical flip here.
    """
    def __init__(self, model):
        import torch
        from safetensors.torch import load_file
        norm = load_file(str(S.source_checkpoint(CTX["task"]) / "policy_preprocessor_step_5_normalizer_processor.safetensors"))
        self.mean = {k: norm[k + ".mean"].cuda() for k in ("observation.state", "action")}
        self.std = {k: norm[k + ".std"].cuda().clamp_min(1e-6) for k in ("observation.state", "action")}
        tokens = model.model.vlm_with_expert.processor.tokenizer([S.TASKS[CTX["task"]]["text"] + "\n"], return_tensors="pt",
                                                                 padding="max_length", max_length=48, truncation=True)
        self.tokens = tokens["input_ids"].cuda(); self.mask = tokens["attention_mask"].bool().cuda()

    def batch(self, images, states, actions=None):
        import torch
        images = torch.flip(torch.as_tensor(np.ascontiguousarray(images), device="cuda"), dims=[2])
        states = torch.as_tensor(np.ascontiguousarray(states), device="cuda", dtype=torch.float32); n = len(states)
        batch = {"observation.state": ((states - self.mean["observation.state"]) / self.std["observation.state"]).to(torch.bfloat16),
                 "observation.language.tokens": self.tokens.expand(n, -1),
                 "observation.language.attention_mask": self.mask.expand(n, -1),
                 "observation.images.camera1": images[:, 0].permute(0, 3, 1, 2).to(torch.bfloat16) / 255}
        if actions is not None:
            a = torch.as_tensor(np.asarray(actions), device="cuda", dtype=torch.float32)
            batch["action"] = ((a - self.mean["action"]) / self.std["action"]).to(torch.bfloat16)
        return batch

    def decode(self, prediction):
        return (prediction.float() * self.std["action"] + self.mean["action"]).cpu().numpy()


# ----------------------------------------------------------------------------------------------- install
def configure_task(task, robot, run):
    CTX.update(task=task, robot=robot, run=Path(run))
    CTX["xml_env"] = CTX.get("xml_env") or make_env(task, "Panda", size=64)
    gp = Path(run) / "shared/gripper_aperture.npz"
    CTX["gripper"] = dict(np.load(gp)) if gp.exists() else None
    VP.source_model = source_model; FP.source_model = source_model
    VP.ik = ik; FP.ik = ik
    VP.copy_scene = copy_scene; FP.copy_scene = copy_scene
    D.source_features = task_features
    PL.load_model = load_model; PL.InputContract = InputContract
    X.SourcePool = SourcePool; X.Bank = Bank; X.rollout = rollout
    V.Bank = Bank; V.rollout = rollout
    V.configure = lambda run: type("Cfg", (), {"make_env": staticmethod(lambda size=256: rollout_env())})
