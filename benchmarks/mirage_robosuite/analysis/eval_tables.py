"""Tables from traced evaluations (analysis/out/eval_*.json) and success summaries of old + new runs.

  python eval_tables.py reeval      class distribution + grasp geometry per checkpoint, reproduction vs sealed eval
  python eval_tables.py abl         success per method x K (old xr2s_runs + new xr2s_abl), pooled over seeds, Fisher tests
"""
import collections
import glob
import gzip
import json
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, "/mnt/data-hdd/chiyounk/xbench2/code")
from xr2s_summary import cell as cell_results, wilson  # noqa: E402

B = Path("/mnt/data-hdd/chiyounk/xbench2"); OUT = B / "analysis/out"
CELLS = ["lift_UR5e", "lift_Kinova3", "can_UR5e", "can_Kinova3"]


def fisher(a, n1, b, n2):
    """Two-sided Fisher exact p for a/n1 vs b/n2."""
    tot = a + b; N = n1 + n2

    def p(x):
        return math.comb(n1, x) * math.comb(n2, tot - x) / math.comb(N, tot)
    p0 = p(a); lo = max(0, tot - n2); hi = min(tot, n1)
    return min(1.0, sum(p(x) for x in range(lo, hi + 1) if p(x) <= p0 * (1 + 1e-9)))


def closing_geometry(path):
    tr = json.load(gzip.open(Path(path) / "trace.json.gz", "rt"))["steps"]
    idx = [i for i, x in enumerate(tr) if x["action"][6] > 0]
    if not idx:
        return None
    e = np.array(tr[idx[0]]["eef_xyz"]); o = np.array(tr[idx[0]]["plate_xyz"])
    return (e - o).tolist()


def reeval():
    rows = json.load(open(OUT / "eval_reeval.json"))
    spec = {}
    for f in glob.glob(str(B / "analysis/reeval/*/*/source.json")):
        s = json.loads(Path(f).read_text()); spec[(Path(f).parent.parent.name, Path(f).parent.name)] = s
    by = collections.defaultdict(list)
    for r in rows:
        p = Path(r["path"]); by[(p.parent.parent.name, p.parent.name)].append(r)
    order = ["pretrained_K00", "b_feasible_lora_K00", "fixed_source_train_K04", "our_full_K04", "fixed_source_train_K16", "our_full_K16"]
    out = []
    for cs in sorted({k[0] for k in by}):
        for ck in order:
            rs = by.get((cs, ck))
            if not rs:
                continue
            c = collections.Counter(r["cls"] for r in rs); n = len(rs)
            g = [closing_geometry(r["path"]) for r in rs]; g = np.array([x for x in g if x is not None])
            gs = np.array([closing_geometry(r["path"]) for r in rs if r["success"] and closing_geometry(r["path"])] or [[np.nan] * 3])
            gf = np.array([closing_geometry(r["path"]) for r in rs if not r["success"] and closing_geometry(r["path"])] or [[np.nan] * 3])
            # reproduction against the sealed evaluation of the same checkpoint
            s = spec[(cs, ck)]; run = Path(s["run"]); agree = 0; m = 0
            ev = json.loads((run / "evaluated_checkpoints.json").read_text())
            key = next(e["evaluation_key"] for e in ev if e["checkpoint_sha256"] == s["checkpoint_sha256"])
            for r in rs:
                i = int(Path(r["path"]).name.split("_")[1]); f = run / "evaluations" / key / f"episode_{i:04d}/result.json"
                if f.exists():
                    m += 1; agree += json.loads(f.read_text())["success"] == r["success"]
            sealed = sum(json.loads(Path(f).read_text())["success"] for f in glob.glob(str(run / "evaluations" / key / "episode_*/result.json")))
            out.append(dict(cell_seed=cs, checkpoint=ck, n=n, success=c["success"], sealed_success=sealed, agreement=agree / max(m, 1),
                            classes=dict(c), close_xy_all=float(np.median(np.linalg.norm(g[:, :2], axis=1))) if len(g) else None,
                            close_dx_all=float(np.median(g[:, 0])) if len(g) else None,
                            close_xy_success=float(np.nanmedian(np.linalg.norm(gs[:, :2], axis=1))),
                            close_xy_fail=float(np.nanmedian(np.linalg.norm(gf[:, :2], axis=1)))))
            o = out[-1]
            print(f"{cs:15s} {ck:24s} succ {o['success']:2d}/{n} (sealed {sealed:2d}, agree {o['agreement']:.2f}) "
                  f"close|xy| all {o['close_xy_all'] or float('nan'):.3f} dx {o['close_dx_all'] or float('nan'):+.3f} "
                  f"succ {o['close_xy_success']:.3f} fail {o['close_xy_fail']:.3f}  {dict(c)}")
    json.dump(out, open(OUT / "reeval_tables.json", "w"), indent=1)


def abl():
    pooled = collections.defaultdict(lambda: [0, 0, set()]); per = {}
    runs = list((B / "xr2s_runs").glob("*_s[0-9]")) + [p for p in (B / "xr2s_abl").glob("*_s[0-9]_[AB]")]
    for run in runs:
        if not (run / "EVALUATION_FINISHED.json").exists():
            continue
        task, robot = run.name.split("_")[:2]
        for (m, k, seed), (s, n) in cell_results(run).items():
            v = pooled[(f"{task}_{robot}", m, k)]; v[0] += s; v[1] += n; v[2].add(seed); per[(f"{task}_{robot}", m, k, seed)] = (s, n)
    methods = ["pretrained", "b_feasible_lora", "fixed_source_train", "random_lora", "selection_only", "random_add", "retarget_only",
               "our_full", "our_full_gated"]
    table = []; comps = []
    for c in CELLS:
        print(f"\n== {c}")
        for m in methods:
            line = []
            for k in (0, 1, 2, 4, 8, 16):
                v = pooled.get((c, m, k))
                if v:
                    line.append(f"K{k}:{100 * v[0] / v[1]:5.1f}%({v[0]}/{v[1]})")
                    table.append(dict(cell=c, method=m, K=k, success=v[0], n=v[1], seeds=sorted(v[2])))
            if line:
                print(f"  {m:20s} " + "  ".join(line))
        for k in (4, 8, 16):
            for a, b in [("selection_only", "fixed_source_train"), ("random_add", "selection_only"), ("our_full", "selection_only"),
                         ("our_full_gated", "our_full"), ("random_lora", "fixed_source_train"), ("retarget_only", "fixed_source_train")]:
                sa = {x[3] for x in per if x[:3] == (c, a, k)}; sb = {x[3] for x in per if x[:3] == (c, b, k)}; common = sorted(sa & sb)
                if not common:
                    continue
                va = [sum(per[(c, a, k, x)][i] for x in common) for i in (0, 1)]; vb = [sum(per[(c, b, k, x)][i] for x in common) for i in (0, 1)]
                comps.append(dict(cell=c, K=k, a=a, b=b, a_s=va[0], a_n=va[1], b_s=vb[0], b_n=vb[1], seeds=common, p=fisher(va[0], va[1], vb[0], vb[1])))
                print(f"    K{k:2d} {a} {100*va[0]/va[1]:5.1f}% vs {b} {100*vb[0]/vb[1]:5.1f}%  diff {100*(va[0]/va[1]-vb[0]/vb[1]):+5.1f}pp  "
                      f"Fisher p={comps[-1]['p']:.3f}  seeds={common}")
    json.dump(dict(table=table, comparisons=comps), open(OUT / "abl_table.json", "w"), indent=1)


if __name__ == "__main__":
    globals()[sys.argv[1]]()
