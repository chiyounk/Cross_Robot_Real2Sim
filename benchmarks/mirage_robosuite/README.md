# Repo method on the Mirage robosuite benchmark

This folder runs this repository's cross-embodiment benchmark pipeline (`cross_robot_real2sim.benchmark` at commit `b4e1c66`: source selection, static retargeting, LoRA training and the target-rollout feedback loop) on the robosuite Lift and PickPlaceCan tasks with the target robots of the Mirage benchmark (UR5e and Kinova3, both with the default Robotiq85 gripper). The source robot is the Franka Panda. It also contains the scripts used to measure the Mirage baselines on the same cells.

Results: [`results/mirage_robosuite_20261210/`](../../results/mirage_robosuite_20261210/README.md) · Overview and limitations: [`docs/05-external-evaluation.md`](../../docs/05-external-evaluation.md)

Scope: This is an external evaluation of the method on a public benchmark. It is not a reproduction of an experiment in this repository, whose own common case is LIBERO plate pushing on a fixed-body GR1. The repo's diagnosis, retrieval and contact-offset logic were designed for planar plate pushing. They run here unchanged except for the task-integration changes listed in [ADAPTATION.md](ADAPTATION.md). Those changes were made by the evaluators, not the original authors.

## What is reused and what is adapted

The adapter imports the repo modules and replaces only task and embodiment integration (environment factory, source pool, object/goal features, input contract, gripper aperture in static renders, a MuJoCo 2.3.2 shim). The full list and the checks performed are in [ADAPTATION.md](ADAPTATION.md). The loop itself (`experiment.adapt`), training (`learning.train`), evaluation (`evaluation.evaluate`), the method registry, the interaction ledger and the protocol hash guard are the repo's own.

Two analysis-only variants are registered by the adapter and are not repo methods:

- `random_add`: the `selection_only` branch, but unused sources are added in a seeded random order. It separates failure-guided ranking from simply adding more source data.
- `our_full_gated`: `our_full`, but a successful adaptation rollout adds no new source data. The scheduled updates still run on the existing data.

## Source policy

The source policy is SmolVLA fine-tuned on the Panda robomimic PH demonstrations of each task:

- Base: `lerobot/smolvla_libero` weights. The input config is reduced to one camera (`agentview`, 256 px) and the 8-D LIBERO-layout state.
- Data: robomimic Panda PH demonstrations, re-rendered at 256 px ([`scripts/render_robomimic.sh`](scripts/render_robomimic.sh)) and converted to LeRobot format ([`tools/robomimic_to_lerobot.py`](tools/robomimic_to_lerobot.py)).
- Training: 20,000 steps, batch 32, vision encoder frozen, expert only ([`scripts/train_source.sh`](scripts/train_source.sh)).
- Source-robot success: on the Panda, Mirage's runner measured Lift 50/50 and Can 33/50.

The same policy is used for the Mirage baselines and for the repo methods.

## Layout

| Path | Contents |
| --- | --- |
| `adapter/xb_setup.py`, `adapter/xb_adapter.py` | Task table and import order; the adapter that patches the repo modules for robosuite Lift/Can |
| `adapter/xb_run.py` | Entry point: `prepare`, `adapt`, `evaluate`, or `run` (all three) on one task/robot cell |
| `adapter/diag_start.py` | Diagnostic only: the pretrained policy on a target from controlled starts. Not part of any benchmark row |
| `configs/main/`, `configs/ablation/` | Run configurations (methods, budgets, seeds, state seeds) for the main runs and the ablation runs |
| `configs/mirage_vla/` | Mirage runner configurations for the SmolVLA baseline rows |
| `scripts/` | Launch and scheduling scripts for the source policy, the Mirage baselines and the repo-method runs |
| `mirage/xb_cross_paint.py` | Our ROS-free cross-painting function and where it hooks into the Mirage runner |
| `mirage/PATCHES_mirage.txt`, `mirage/BENCHMARK_NOTES.md` | Compatibility patches applied to the Mirage forks; reference numbers and protocols of Mirage, Shadow and MOTIF |
| `tools/export_results.py` | Builds the compact result export from the raw run folders |
| `tools/xr2s_summary.py`, `tools/mirage_count.py` | Summary and counting helpers used during the runs |
| `analysis/` | Stage analysis: failure taxonomy, traced re-evaluation, label replay, ablation tables, CSV export |

## Reproduce

The scripts are kept exactly as they were run. They contain the original host's paths (`B=/mnt/data-hdd/...`), so change that variable and the paths derived from it on another host.

1. Mirage runtime: `scripts/setup_mirage.sh` installs the Mirage robosuite, robomimic and mimicgen forks with MuJoCo 2.3.2 into `venv_mirage`. Then apply the changes in `mirage/PATCHES_mirage.txt` and the insertions in [`mirage/HOOKS.md`](mirage/HOOKS.md) (SmolVLA policy, cross-painting). The Mirage code is not redistributed here because its repository has no license file.
2. Source data and policy: Download robomimic `lift/ph` and `can/ph` `low_dim_v141.hdf5`, then run `scripts/render_robomimic.sh TASK`, `tools/robomimic_to_lerobot.py TASK OUT` and `scripts/train_source.sh TASK 20000`.
3. Mirage baselines: `scripts/run_mirage_vla.sh CONFIG LOG [simcp]` runs one config from `configs/mirage_vla/`: naive, Oracle, or naive config plus `simcp` for cross-painting (`XB_SIMCP_DILATE=0`). Each seed runs 10 episodes; 5 seeds per cell.
4. Repo methods: Run `scripts/run_xr2s.sh LOG prepare --task lift --robot UR5e --run-dir RUN --config configs/main/lift_s0.json` to write the state banks and protocol, then `scripts/run_xr2s.sh LOG run --run-dir RUN` to adapt every method and evaluate them. The runs use the repo's `.venv` packages through `adapter/xb_setup.py`. `scripts/sched_xr2s.sh` and `scripts/sched_abl.sh` queue the main and ablation runs on one GPU.
5. Export: `python tools/export_results.py --xbench ROOT --out results/mirage_robosuite_20261210`, then `python analysis/export_stage_tables.py ...` for the stage-analysis tables.

Runs follow the repo protocol:

- Adaptation and evaluation state banks are disjoint.
- Every started target episode is ledgered.
- Checkpoints are the last weights after the predeclared updates.
- Code and state hashes are checked before evaluation.
- Runs that were invalidated (an early initial-pose bug, and GPU out-of-memory crashes) were discarded and never resumed; see ADAPTATION.md.
