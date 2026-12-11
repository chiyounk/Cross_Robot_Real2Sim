#!/usr/bin/env python3
"""Turn the stage-analysis outputs (analysis/out, analysis/label_replay) into small CSV tables for publication.

Read-only. Absolute trace paths are dropped. Usage:
  python export_stage_tables.py --analysis /path/to/xbench2/analysis --out results/mirage_robosuite_20261210/stage_analysis \
      --metrics results/mirage_robosuite_20261210/metrics.csv
"""
import argparse
import collections
import csv
import json
import math
from pathlib import Path

CLASSES = ["success", "reach_fail", "near_no_grasp", "grasp_no_lift", "lift_lost", "drop_in_transit", "release_near_bin", "held_at_timeout"]


def clean(v):
    if isinstance(v, float):
        return "" if math.isnan(v) else round(v, 5)
    if isinstance(v, (list, tuple)):
        return " ".join(str(clean(x)) for x in v)
    return v


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows({k: clean(v) for k, v in r.items()} for r in rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--analysis", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--metrics", required=True, type=Path, help="metrics.csv written by tools/export_results.py")
    a = ap.parse_args(); src = a.analysis / "out"; out = a.out; out.mkdir(parents=True, exist_ok=True)

    rows = []
    for r in json.loads((src / "reeval_tables.json").read_text()):
        row = {k: v for k, v in r.items() if k != "classes"}
        row.update({f"n_{c}": r["classes"].get(c, 0) for c in CLASSES if c != "success"}); rows.append(row)
    write(out / "reeval_checkpoints_seed0.csv", rows)

    # Traced ablation evaluations carry the checkpoint digest, not K: recover K from the exported metrics.csv.
    budget = {}
    with a.metrics.open() as f:
        for r in csv.DictReader(f):
            budget[(f"{r['task']}_{r['robot']}", r["method"], int(r["training_seed"]), r["checkpoint_sha256"])] = int(r["budget_K"])
    counts = collections.defaultdict(collections.Counter); unmatched = 0
    for r in json.loads((src / "eval_abl.json").read_text()):
        k = budget.get((r["cell"], r["method"], r["seed"], r["checkpoint"]))
        if k is None:
            unmatched += 1; continue
        counts[(r["cell"], r["method"], k)]["success" if r["success"] else r["cls"]] += 1
    rows = [dict(cell=c, method=m, budget_K=k, n=sum(v.values()), **{f"n_{x}": v.get(x, 0) for x in CLASSES}) for (c, m, k), v in sorted(counts.items())]
    write(out / "failure_types_ablation_runs.csv", rows)
    print("ablation episodes without a K match:", unmatched)

    keep = ["cell", "method", "seed", "k", "success", "cls", "diagnose", "response_gain", "new_anchors", "grasp_steps", "rise_m"]
    write(out / "adaptation_rollouts.csv", [{k: r.get(k) for k in keep} for r in json.loads((src / "adaptation_episodes.json").read_text())])

    rows = []
    for f in sorted((a.analysis / "label_replay").glob("*.json")):
        for r in json.loads(f.read_text()):
            rows.append({k: r.get(k) for k in ["task", "robot", "demo", "kind", "steps", "ik_feasible", "success", "success_step"]})
    write(out / "label_replay.csv", rows)

    write(out / "offset_search.csv", [{k: v for k, v in r.items() if k in ["cell", "seed", "round", "demo", "offset", "at_vertical_bound"]}
                                      for r in json.loads((src / "offsets.json").read_text())])
    write(out / "retrieval_rankings.csv", [{k: v for k, v in r.items()} for r in json.loads((src / "retrieval.json").read_text())])
    rows = []
    for r in json.loads((src / "composition.json").read_text()):
        r = dict(r); r["lookahead_L"] = " ".join(f"L{k}:{v}" for k, v in sorted(r["lookahead_L"].items())); rows.append(r)
    write(out / "training_data_composition.csv", rows)
    print("wrote", sorted(p.name for p in out.glob("*.csv")))


if __name__ == "__main__":
    main()
