"""Analysis-only re-evaluation of already frozen checkpoints with per-step traces (for failure taxonomy).

Re-runs the adapter's rollout (same sealed evaluation states, same inference seed) and writes into a separate analysis
folder with its own ledger: the sealed run directory is only read, never written.

  python xb_reeval.py --run-dir RUN --out OUT pretrained:0 b_feasible_lora:0 our_full:4 ...
"""
import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "/mnt/data-hdd/chiyounk/xbench2/repo_adapter")
os.environ["XB_EVAL_TRACE"] = "1"
import xb_setup as S  # noqa: F401  (import order)
import xb_adapter as A
from cross_robot_real2sim.benchmark import core as C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-dir", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("specs", nargs="+"); args = ap.parse_args()
    run = Path(args.run_dir).resolve(); out = Path(args.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    cell = json.loads((run / "cell.json").read_text()); config = json.loads((run / "config.json").read_text())
    seed = config["training_seeds"][0]
    A.configure_task(cell["task"], cell["robot"], run)
    import torch
    bank = A.Bank(run, "evaluation"); ledger = C.Ledger(out / "rollouts.jsonl")
    for spec in args.specs:
        method, k = spec.split(":"); k = int(k)
        rec = json.loads((run / "methods" / f"seed_{seed}" / method / f"K_{k:02d}.json").read_text())
        folder = out / f"{method}_K{k:02d}"; folder.mkdir(exist_ok=True)
        C.dump(folder / "source.json", dict(run=str(run), method=method, budget_K=k, seed=seed, checkpoint=rec["checkpoint"],
                                            checkpoint_sha256=rec["checkpoint_sha256"]))
        todo = [i for i in range(len(bank)) if not (folder / f"episode_{i:04d}" / "result.json").exists()]
        if not todo:
            continue
        ck = rec["checkpoint"]
        model = A.load_model(adapter=ck is not None, adapter_path=run / ck if ck else None); contract = A.InputContract(model)
        try:
            for i in todo:
                row, _, _ = A.rollout(None, bank, i, model, contract, ledger, method, seed, rec["checkpoint_sha256"], config,
                                      "evaluation", folder / f"episode_{i:04d}")
                print(json.dumps(dict(spec=spec, index=i, success=row["success"], steps=row["steps"])), flush=True)
        finally:
            del model, contract; torch.cuda.empty_cache()
    print("REEVAL_DONE", flush=True)


if __name__ == "__main__":
    main()
