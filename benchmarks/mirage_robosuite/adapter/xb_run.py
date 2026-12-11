"""CLI: prepare / adapt / evaluate / all for one (task, target robot) cell using the repo benchmark pipeline.

  python xb_run.py prepare --task lift --robot UR5e --run-dir RUN --config cfg.json
  python xb_run.py run     --run-dir RUN          # adaptation (repo experiment.adapt) then sealed evaluation (repo evaluation.evaluate)
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import traceback

import xb_setup as S  # noqa: F401  (import order)
import xb_adapter as A
from cross_robot_real2sim.benchmark import core as C, experiment as X, evaluation as V

HERE = Path(__file__).resolve().parent


def code_hashes():
    import inspect
    import vla_pilot_processing as VP, vla_feedback_processing as FP, vla_feedback_rollouts as FR
    out = {p.name: C.digest(p) for p in sorted(HERE.glob("*.py"))}
    for p in sorted((S.REPO / "src/cross_robot_real2sim/benchmark").glob("*.py")):
        out["repo/" + p.name] = C.digest(p)
    for mod in (VP, FP, FR):
        out["repo/scripts/" + Path(mod.__file__).name] = C.digest(mod.__file__)
    return out


def progress(run, stage, details):
    event = dict(at=datetime.now(timezone.utc).isoformat(), stage=stage, details=details)
    with (run / "progress.jsonl").open("a") as f:
        f.write(json.dumps(event) + "\n")
    print(json.dumps(event), flush=True)


def prepare(run, task, robot, config):
    if (run / "protocol.json").exists():
        raise FileExistsError("Prepared run is never overwritten")
    run.mkdir(parents=True, exist_ok=True); (run / "shared").mkdir(exist_ok=True)
    config = C.validate(config); C.dump(run / "config.json", config); C.dump(run / "cell.json", dict(task=task, robot=robot))
    A.configure_task(task, robot, run)
    start = time.monotonic()
    env = A.make_env()
    try:
        A.calibrate_gripper(env, run / "shared/gripper_aperture.npz")
    finally:
        env.close()
    A.configure_task(task, robot, run)  # load aperture table
    A.make_banks(run, config)
    pool = A.SourcePool(run)
    try:
        meta = pool.inspect()
    finally:
        pool.close()
    import torch
    protocol = dict(created_at=datetime.now(timezone.utc).isoformat(), task=task, robot=robot, config_sha256=C.object_hash(config),
                    code_sha256=code_hashes(), state_files={p.name: C.digest(p) for p in sorted((run / "states").glob("*"))},
                    shared_assets={p.name: C.digest(p) for p in sorted((run / "shared").glob("*.npz"))},
                    source_hdf5_sha256=C.digest(S.TASKS[task]["hdf5"]),
                    source_checkpoint=str(S.source_checkpoint(task)), source_weight_sha256=C.digest(S.source_checkpoint(task) / "model.safetensors"),
                    hardware=dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__),
                    common_target=f"{robot} + default Robotiq85 gripper (Mirage target setting), robosuite 1.4.1 Mirage fork",
                    initial_controller="OSC_POSE 20 Hz, 50 predicted actions, 5 executed, 10 flow steps",
                    selection_rule="No final evaluation model/hyperparameter selection; fixed last checkpoint at each allowed K",
                    eligible_source_episodes=meta["eligible_count"], preparation_wall_seconds=time.monotonic() - start,
                    methods={n: C.asdict(C.METHODS[n]) for n in config["methods"]})
    C.dump(run / "protocol.json", protocol)
    progress(run, "prepared", dict(eligible=meta["eligible_count"], states=json.loads((run / "states/manifest.json").read_text())["counts"]))


def check(run):
    p = json.loads((run / "protocol.json").read_text()); config = json.loads((run / "config.json").read_text())
    if p["config_sha256"] != C.object_hash(config):
        raise RuntimeError("Configuration changed after preregistration")
    if p["code_sha256"] != code_hashes():
        raise RuntimeError("Code changed after preregistration; create a new run")
    for name, sha in p["state_files"].items():
        if C.digest(run / "states" / name) != sha:
            raise RuntimeError("Sealed state bank changed")
    return config, p


def execute(run, phase="all"):
    config, p = check(run)
    A.configure_task(p["task"], p["robot"], run)
    if phase in ("all", "adapt") and not (run / "TRAINING_COMPLETE.json").exists():
        X.adapt(run, config, lambda s, d: progress(run, s, d))
    if phase in ("all", "evaluate"):
        check(run)
        V.evaluate(run, config, lambda s, d: progress(run, s, d))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("command", choices=["prepare", "run", "adapt", "evaluate"])
    ap.add_argument("--run-dir", required=True); ap.add_argument("--task"); ap.add_argument("--robot"); ap.add_argument("--config")
    args = ap.parse_args(); run = Path(args.run_dir).resolve()
    try:
        if args.command == "prepare":
            prepare(run, args.task, args.robot, json.loads(Path(args.config).read_text()))
        else:
            execute(run, {"run": "all"}.get(args.command, args.command))
    except Exception:
        run.mkdir(parents=True, exist_ok=True)
        C.dump(run / f"{args.command}_error.json", dict(error=traceback.format_exc())); raise


if __name__ == "__main__":
    main()
