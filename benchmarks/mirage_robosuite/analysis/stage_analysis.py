"""Stage-by-stage analysis of the repo method on the Mirage cells (2026-12-09). Reads only; writes analysis/out/*.

Parts
  taxonomy(trace)      physical failure class of one episode from its per-step trace (object/eef/contacts)
  adaptation_part()    old runs: adaptation episodes of our_full / fixed_source_train -> class vs repo diagnose label
  offsets_part()       stage 3: chosen contact offsets and the static objective's per-pose distances
  retrieval_part()     stage 5: ranking spread, window coverage, rank stability across rounds
  composition_part()   stage 4: data growth, label modes, lookahead L, feedback after successful rollouts
  eval_part(root)      traced evaluations (re-evaluation and new runs) -> class distribution per method/K
"""
import collections
import glob
import gzip
import json
import os
import sys
from pathlib import Path

import numpy as np

B = Path("/mnt/data-hdd/chiyounk/xbench2"); OLD = B / "xr2s_runs"; OUT = B / "analysis/out"; OUT.mkdir(parents=True, exist_ok=True)
CELLS = ["lift_UR5e", "lift_Kinova3", "can_UR5e", "can_Kinova3"]
TABLE_Z = 0.8
CAN_GOAL_XY = np.array([0.1975, 0.4025])
LIFT_CLASSES = ["success", "reach_fail", "near_no_grasp", "grasp_no_lift", "lift_lost"]
CAN_CLASSES = ["success", "reach_fail", "near_no_grasp", "grasp_no_lift", "drop_in_transit", "release_near_bin", "held_at_timeout"]


def side_contacts(row):
    names = []
    for c in row.get("contacts") or []:
        for g in (c["geom1"], c["geom2"]):
            if g.startswith("gripper0_"):
                names.append(g)
    return any("left" in n for n in names), any("right" in n for n in names)


def taxonomy(trace, task, success):
    """Physical failure class from the trace. Thresholds are fixed a priori (not tuned on outcomes)."""
    if not trace:
        return "no_trace", {}
    z = np.array([r["plate_xyz"][2] for r in trace]); xy = np.array([r["plate_xyz"][:2] for r in trace])
    rest = float(np.median(z[:5])); rise = float(z.max() - rest)
    near = min(r["min_gripper_plate_distance_m"] for r in trace) < 0.01
    bil = np.array([all(side_contacts(r)) for r in trace]); grasp_steps = int(bil.sum())
    closed = any(r["action"][6] > 0 for r in trace)
    end_grasp = bool(bil[-5:].any())
    info = dict(rise_m=rise, near=bool(near), grasp_steps=grasp_steps, gripper_closed=bool(closed), end_grasp=end_grasp,
                first_grasp=int(np.argmax(bil)) if grasp_steps else None, steps=len(trace),
                final_goal_xy_m=float(np.linalg.norm(xy[-1] - CAN_GOAL_XY)) if task == "can" else None)
    if success:
        return "success", info
    if not near:
        return "reach_fail", info
    if grasp_steps < 3:
        return "near_no_grasp", info
    if task == "lift":
        return ("grasp_no_lift" if rise < 0.01 else "lift_lost"), info
    if rise < 0.03:
        return "grasp_no_lift", info
    if end_grasp:
        return "held_at_timeout", info
    if info["final_goal_xy_m"] < 0.12:
        return "release_near_bin", info
    return "drop_in_transit", info


def method_dirs(cell, method):
    out = []
    for s in range(3):
        for d in glob.glob(str(OLD / f"{cell}_s{s}/methods/seed_*/{method}")):
            out.append((s, Path(d)))
    return out


def adaptation_part():
    rows = []
    for cell in CELLS:
        task = cell.split("_")[0]
        for method in ["our_full", "fixed_source_train"]:
            for seed, d in method_dirs(cell, method):
                for k in range(1, 17):
                    a = d / f"adaptation_{k:02d}"; fb = d / f"feedback_{k:02d}.json"
                    if not (a / "trace.json").exists():
                        continue
                    res = json.loads((a / "result.json").read_text()); tr = json.loads((a / "trace.json").read_text())["steps"]
                    cls, info = taxonomy(tr, task, res["success"])
                    f = json.loads(fb.read_text()) if fb.exists() else {}
                    dg = f.get("diagnostic", {})
                    rows.append(dict(cell=cell, method=method, seed=seed, k=k, success=res["success"], cls=cls,
                                     diagnose=dg.get("dominant_hypothesis"), failed_episodes=dg.get("failed_episodes"),
                                     response_gain=dg.get("response_gain"), new_anchors=f.get("new_anchors"), **info))
    json.dump(rows, open(OUT / "adaptation_episodes.json", "w"), indent=0)
    return rows


def offsets_part():
    rows = []
    for cell in CELLS:
        for seed, d in method_dirs(cell, "our_full"):
            for fb in sorted(d.glob("feedback_*.json")):
                f = json.loads(fb.read_text())
                if not f.get("data_audit"):
                    continue
                a = json.loads(Path(f["data_audit"]).read_text())
                for s in a["selected"]:
                    o = s.get("optimization") or {}
                    ch = o.get("chosen") or {}
                    zero = next((t for t in o.get("trials", []) if not np.any(t["offset_m"])), None)
                    rows.append(dict(cell=cell, seed=seed, round=int(fb.stem[-2:]), demo=s["demo_id"], offset=s["offset_m"],
                                     at_vertical_bound=bool(abs(s["offset_m"][2] + 0.01) < 1e-6),
                                     chosen_dist=ch.get("finger_plate_signed_distances_m"), zero_dist=zero and zero["finger_plate_signed_distances_m"],
                                     chosen_obj=ch.get("static_objective"), zero_obj=zero and zero["static_objective"]))
    json.dump(rows, open(OUT / "offsets.json", "w"), indent=0)
    return rows


def retrieval_part():
    rows = []
    for cell in CELLS:
        for seed, d in method_dirs(cell, "our_full"):
            prev = None
            for fb in sorted(d.glob("feedback_*.json")):
                f = json.loads(fb.read_text()); r = f.get("rankings") or []
                if not r:
                    continue
                sc = np.array([x["score"] for x in r])
                top = [x["demo_id"] for x in r[:10]]
                rows.append(dict(cell=cell, seed=seed, round=int(fb.stem[-2:]), n=len(r), top1=float(sc[0]), top2=float(sc[1]) if len(sc) > 1 else None,
                                 top10=float(sc[min(9, len(sc) - 1)]), spread_1_10=float(sc[0] - sc[min(9, len(sc) - 1)]), std=float(sc.std()),
                                 window_starts=[x["start"] for x in r[:5]],
                                 overlap_prev_top10=len(set(top) & set(prev)) if prev else None,
                                 chosen=[c["demo_id"] for c in f.get("chosen") or []]))
                prev = top
    json.dump(rows, open(OUT / "retrieval.json", "w"), indent=0)
    return rows


def composition_part():
    rows = []
    for cell in CELLS:
        for seed, d in method_dirs(cell, "our_full"):
            init = json.loads((d / "K_00.json").read_text())["training_anchors"]
            added = 0; after_success = 0; ls = []
            for k in range(1, 17):
                fb = d / f"feedback_{k:02d}.json"
                if not fb.exists():
                    continue
                f = json.loads(fb.read_text()); dg = f["diagnostic"]; g = dg.get("response_gain")
                L = int(np.clip(round(1 / g), 2, 5)) if g and np.isfinite(g) and g > 0 else 4
                if f.get("new_anchors"):
                    added += f["new_anchors"]; ls.append(L)
                    if dg.get("failed_episodes") == 0:
                        after_success += 1
                if k in (4, 8, 16):
                    rows.append(dict(cell=cell, seed=seed, K=k, initial_anchors=init, feedback_anchors=added,
                                     feedback_fraction=added / (init + added), rounds_added_after_success=after_success,
                                     lookahead_L=dict(collections.Counter(ls))))
    json.dump(rows, open(OUT / "composition.json", "w"), indent=0)
    return rows


def eval_part(root, label):
    """root/<cell...>/<method>_K<k>/episode_*/ (re-eval) or run dirs with evaluated_checkpoints.json (new runs)."""
    rows = []
    for ep in glob.glob(str(root / "**/episode_*/trace.json.gz"), recursive=True):
        ep = Path(ep); res = json.loads((ep.parent / "result.json").read_text())
        tr = json.load(gzip.open(ep, "rt"))["steps"]
        cls, info = taxonomy(tr, res["task"], res["success"])
        rows.append(dict(source=label, cell=f"{res['task']}_{res['robot']}", method=res["method"], seed=res["training_seed"],
                         checkpoint=res["checkpoint"], state=res["state_id"], success=res["success"], cls=cls, path=str(ep.parent), **info))
    json.dump(rows, open(OUT / f"eval_{label}.json", "w"), indent=0)
    return rows


if __name__ == "__main__":
    parts = sys.argv[1:] or ["adaptation", "offsets", "retrieval", "composition"]
    for p in parts:
        if p == "reeval":
            r = eval_part(B / "analysis/reeval", "reeval")
        elif p == "abl":
            r = eval_part(B / "xr2s_abl", "abl")
        else:
            r = globals()[f"{p}_part"]()
        print(p, len(r))
