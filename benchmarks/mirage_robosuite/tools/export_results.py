#!/usr/bin/env python3
"""Export compact, reviewable results of the Mirage robosuite track from the raw run folders.

Read-only over the raw runs. Writes:
  metrics.csv           one row per evaluated checkpoint (run, training seed, method, K)
  pooled.csv            per task/robot/method/K, pooled over training seeds, with per-seed counts
  comparisons.csv       predeclared method pairs, pooled over the seeds both methods share, two-sided Fisher exact p
  mirage_baselines.csv  Mirage baselines (SmolVLA source policy and released BC-RNN checkpoints), per seed
  run_records/<run_id>/ config, protocol, state manifest, source-pool audit, interaction counts and feedback provenance

Usage:
  python export_results.py --xbench /path/to/xbench2 --out results/mirage_robosuite_20261210
"""
import argparse
import collections
import csv
import json
import math
import shutil
from pathlib import Path

CELLS = [("lift", "UR5e"), ("lift", "Kinova3"), ("can", "UR5e"), ("can", "Kinova3")]
LABELS = {
    "pretrained": "Pretrained source SmolVLA, executed directly on the target",
    "b_feasible_lora": "B-feasible source + LoRA (frozen after K=0)",
    "fixed_source_train": "Fixed-source additional LoRA (matched updates, no new data)",
    "random_lora": "Random initial source + LoRA",
    "selection_only": "Failure-guided selection only (original Panda labels)",
    "retarget_only": "Failure-guided retargeting only (same sources, corrected labels)",
    "our_full": "Failure-guided selection + retargeting (repo our_full)",
    "random_add": "Analysis control, not a repo method: unused sources added in random order (original labels)",
    "our_full_gated": "Analysis variant, not a repo method: our_full without new data after a successful rollout",
}
PAIRS_MAIN = [("our_full", "fixed_source_train")]
PAIRS_ABL = [("selection_only", "fixed_source_train"), ("random_add", "selection_only"), ("our_full", "selection_only"),
             ("our_full_gated", "our_full"), ("random_lora", "fixed_source_train"), ("retarget_only", "fixed_source_train")]


def wilson(successes, n, z=1.959963984540054):
    """Same Wilson interval as cross_robot_real2sim.benchmark.core.wilson."""
    p = successes / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0. if successes == 0 else max(0., c - d)), (1. if successes == n else min(1., c + d))


def fisher(a, n1, b, n2):
    """Two-sided Fisher exact p for a/n1 vs b/n2."""
    tot = a + b; N = n1 + n2

    def p(x):
        return math.comb(n1, x) * math.comb(n2, tot - x) / math.comb(N, tot)
    p0 = p(a)
    return min(1.0, sum(p(x) for x in range(max(0, tot - n2), min(tot, n1) + 1) if p(x) <= p0 * (1 + 1e-9)))


def checkpoint_rows(run, group):
    task, robot = run.name.split("_")[:2]
    rows = []
    for c in json.loads((run / "evaluated_checkpoints.json").read_text()):
        episodes = [json.loads(f.read_text()) for f in sorted((run / "evaluations" / c["evaluation_key"]).glob("episode_*/result.json"))]
        if not episodes:
            continue
        n = len(episodes); s = sum(bool(r["success"]) for r in episodes); lo, hi = wilson(s, n)
        mean = lambda key: sum(r[key] for r in episodes if r.get(key) is not None) / max(1, sum(r.get(key) is not None for r in episodes))
        rows.append(dict(run_group=group, run_id=run.name, task=task, robot=robot, training_seed=c["training_seed"], method=c["method"],
                         label=LABELS.get(c["method"], c["method"]), budget_K=c["budget_K"],
                         actual_adaptation_rollouts=c["actual_adaptation_rollouts"], evaluated_states=n, successes=s,
                         success_rate=round(s / n, 4), ci95_low=round(lo, 4), ci95_high=round(hi, 4),
                         mean_final_goal_error_m=round(mean("goal_error_m"), 4), mean_best_goal_error_m=round(mean("best_goal_error_m"), 4),
                         optimizer_updates=c["optimizer_updates"], source_demonstrations=len(c["unique_source_demos"]),
                         training_anchors=c["training_anchors"], checkpoint_sha256=c["checkpoint_sha256"], evaluation_key=c["evaluation_key"],
                         evaluation_status=c["evaluation_status"]))
    return rows


def interaction_counts(run):
    events = [json.loads(line) for line in (run / "rollouts.jsonl").read_text().splitlines() if line.strip()]
    started = collections.Counter(e.get("role") for e in events if e.get("event") == "started")
    finished = {e["episode_id"] for e in events if e.get("event") == "finished"}
    unfinished = sum(e.get("event") == "started" and e["episode_id"] not in finished for e in events)
    return dict(started_by_role=dict(started), started_but_no_finished=unfinished)


def export_run(run, dest):
    dest.mkdir(parents=True, exist_ok=True)
    for name in ["config.json", "cell.json", "protocol.json", "method_status.json", "TRAINING_COMPLETE.json", "EVALUATION_FINISHED.json"]:
        if (run / name).exists():
            shutil.copyfile(run / name, dest / name)
    if (run / "states/manifest.json").exists():
        (dest / "states").mkdir(exist_ok=True); shutil.copyfile(run / "states/manifest.json", dest / "states/manifest.json")
    if (run / "shared/source_pool.json").exists():
        shutil.copyfile(run / "shared/source_pool.json", dest / "source_pool.json")
    for f in sorted((run / "methods").rglob("*.json")):
        if f.name == "initial_selection.json" or f.name.startswith("feedback_"):
            target = dest / "provenance" / f.relative_to(run / "methods"); target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(f, target)
    (dest / "interaction_counts.json").write_text(json.dumps(interaction_counts(run), indent=1) + "\n")


def mirage_count(path):
    text = path.read_text(); text = text[:text.index("}{") + 1] if "}{" in text else text
    d = json.loads(text)
    return int(sum(d["Num_Success"])), int(d["Num Rollouts"])


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--xbench", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(); out = a.out; out.mkdir(parents=True, exist_ok=True)
    runs = [(p, "main") for t, r in CELLS for p in sorted((a.xbench / "xr2s_runs").glob(f"{t}_{r}_s[0-9]"))]
    runs += [(p, "ablation") for t, r in CELLS for p in sorted((a.xbench / "xr2s_abl").glob(f"{t}_{r}_s[0-9]_[AB]"))]
    rows = []
    for run, group in runs:
        if not (run / "EVALUATION_FINISHED.json").exists():
            raise SystemExit(f"unfinished run: {run}")
        rows += checkpoint_rows(run, group); export_run(run, out / "run_records" / run.name)
    write_csv(out / "metrics.csv", rows)

    per = {}
    for r in rows:
        per[(r["task"], r["robot"], r["method"], r["budget_K"], r["training_seed"])] = (r["successes"], r["evaluated_states"])
    pooled = []
    for (t, rb, m, k) in sorted({key[:4] for key in per}, key=lambda x: (CELLS.index((x[0], x[1])), list(LABELS).index(x[2]), x[3])):
        seeds = sorted(sd for (t2, r2, m2, k2, sd) in per if (t2, r2, m2, k2) == (t, rb, m, k))
        s = sum(per[(t, rb, m, k, sd)][0] for sd in seeds); n = sum(per[(t, rb, m, k, sd)][1] for sd in seeds); lo, hi = wilson(s, n)
        pooled.append(dict(task=t, robot=rb, method=m, budget_K=k, successes=s, n=n, success_rate=round(s / n, 4), ci95_low=round(lo, 4),
                           ci95_high=round(hi, 4), training_seeds=" ".join(map(str, seeds)),
                           per_seed=" ".join(f"{per[(t, rb, m, k, sd)][0]}/{per[(t, rb, m, k, sd)][1]}" for sd in seeds)))
    write_csv(out / "pooled.csv", pooled)

    comps = []
    for t, rb in CELLS:
        for pairs, ks in [(PAIRS_MAIN, (1, 2, 4, 8, 16)), (PAIRS_ABL, (4, 8, 16))]:
            for k in ks:
                for ma, mb in pairs:
                    sa = {key[4] for key in per if key[:4] == (t, rb, ma, k)}; sb = {key[4] for key in per if key[:4] == (t, rb, mb, k)}
                    common = sorted(sa & sb)
                    if not common:
                        continue
                    va = [sum(per[(t, rb, ma, k, sd)][i] for sd in common) for i in (0, 1)]
                    vb = [sum(per[(t, rb, mb, k, sd)][i] for sd in common) for i in (0, 1)]
                    comps.append(dict(task=t, robot=rb, budget_K=k, method_a=ma, method_b=mb, a_successes=va[0], a_n=va[1], b_successes=vb[0],
                                      b_n=vb[1], difference_pp=round(100 * (va[0] / va[1] - vb[0] / vb[1]), 1),
                                      fisher_p_two_sided=round(fisher(va[0], va[1], vb[0], vb[1]), 4), training_seeds=" ".join(map(str, common))))
    write_csv(out / "comparisons.csv", comps)

    base = []
    for policy, folder, modes in [("smolvla_panda_finetuned", "mirage_runs/vla", ["naive", "simcp", "oracle"]),
                                  ("bc_rnn_released_mirage_checkpoint", "mirage_runs/repro", ["naive", "simcp", "simcpnodil", "mirage"])]:
        for t, rb in CELLS:
            for mode in modes:
                for d in sorted((a.xbench / folder).glob(f"{t}_{rb}_{mode}_s[0-9]")):
                    s, n = mirage_count(d / "target.txt")
                    base.append(dict(policy=policy, task=t, robot=rb, mode=mode, seed=d.name.rsplit("_s", 1)[1], successes=s, n=n))
        if policy.startswith("smolvla"):
            for t in ("lift", "can"):
                for d in sorted((a.xbench / folder).glob(f"{t}_Panda_source_s[0-9]")):
                    s, n = mirage_count(d / "source.txt")
                    base.append(dict(policy=policy, task=t, robot="Panda", mode="source_robot", seed=d.name.rsplit("_s", 1)[1], successes=s, n=n))
    write_csv(out / "mirage_baselines.csv", base)
    print(f"{len(rows)} checkpoint rows from {len(runs)} runs, {len(pooled)} pooled rows, {len(comps)} comparisons, {len(base)} baseline rows")


if __name__ == "__main__":
    main()
