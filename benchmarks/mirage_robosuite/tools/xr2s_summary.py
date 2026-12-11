"""Summarise repo-pipeline (xr2s) runs: success per method x K with Wilson 95% CIs.

  python xr2s_summary.py RUN_DIR [--oneline]        one cell
  python xr2s_summary.py --all [--json OUT]         every cell/seed under xr2s_runs, pooled over training seeds
"""
import glob
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path("/mnt/data-hdd/chiyounk/xbench2/xr2s_runs")


def wilson(s, n, z=1.959963984540054):
    if n <= 0:
        return None, None
    p = s / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den; d = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (0. if s == 0 else max(0., c - d)), (1. if s == n else min(1., c + d))


def cell(run):
    run = Path(run); out = {}
    path = run / "evaluated_checkpoints.json"
    if not path.exists():
        return out
    for e in json.loads(path.read_text()):
        rows = [json.loads(Path(f).read_text()) for f in glob.glob(str(run / "evaluations" / e["evaluation_key"] / "episode_*/result.json"))]
        out[(e["method"], e["budget_K"], e["training_seed"])] = (sum(r["success"] for r in rows), len(rows))
    return out


def main():
    args = sys.argv[1:]
    if args and args[0] != "--all":
        res = cell(args[0])
        if "--oneline" in args:
            keep = [(m, k) for m in ("pretrained", "b_feasible_lora", "fixed_source_train", "our_full") for k in (0, 16)]
            print(" | ".join(f"{m}@K{k} {s}/{n}" for (m, k, _), (s, n) in sorted(res.items()) if (m, k) in keep))
        else:
            for (m, k, seed), (s, n) in sorted(res.items()):
                lo, hi = wilson(s, n); print(f"{m:20s} K={k:2d} seed={seed}  {s:2d}/{n}  {100*s/max(n,1):5.1f}%  [{100*lo:.0f},{100*hi:.0f}]")
        return
    pooled = defaultdict(lambda: [0, 0, []])
    for run in sorted(ROOT.glob("*_s[0-9]")):
        task, robot, _ = run.name.split("_")
        for (m, k, seed), (s, n) in cell(run).items():
            v = pooled[(task, robot, m, k)]; v[0] += s; v[1] += n; v[2].append(seed)
    rows = []
    for (task, robot, m, k), (s, n, seeds) in sorted(pooled.items()):
        lo, hi = wilson(s, n); rows.append(dict(task=task, robot=robot, method=m, K=k, success=s, n=n, rate=s / n, ci=[lo, hi], seeds=sorted(seeds)))
        print(f"{task:4s} {robot:7s} {m:20s} K={k:2d}  {s:3d}/{n:3d}  {100*s/n:5.1f}%  [{100*lo:.0f},{100*hi:.0f}]  seeds={sorted(seeds)}")
    if "--json" in args:
        Path(args[args.index("--json") + 1]).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
