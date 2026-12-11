# External evaluation: GR1 full profile and the Mirage robosuite benchmark

This page records two evaluations of the repository's VLA benchmark pipeline (`cross_robot_real2sim.benchmark`, code as of commit `b4e1c66`). Both were run on a separate host (one RTX 4090) between 2026-12-04 and 2026-12-09.

1. GR1 full profile. The repository's own `configs/benchmark/full.json` (LIBERO plate pushing, Panda → fixed-body GR1, 10 methods, K = 0–16). It fills the "configured, no results" entry in [EXPERIMENTS.md](../benchmark/EXPERIMENTS.md).
2. Mirage robosuite benchmark. The same pipeline on the public cross-embodiment benchmark of Mirage (Chen et al., RSS 2024), with Lift and Can, Panda → UR5e / Kinova3, compared with Mirage's own modes and analyzed stage by stage.

Every number is a measured count from the runs linked below. No result was tuned on the evaluation states.

## Summary

| | GR1 full profile | Mirage robosuite |
| --- | --- | --- |
| Task / robots | LIBERO plate pushing, Panda → GR1 right arm + Robotiq85 | Lift, Can; Panda → UR5e, Kinova3 |
| Methods | All 10 of the full profile | 4 main + 3 repository ablations + 2 analysis variants |
| Seeds × evaluation states | 1 × 50 | 3 × 50 |
| Outcome | 0/50 at every checkpoint for every method | Lift: `our_full` beats matched-update training by +22 to +47 pp at K=2–8 on both Lift cells and at K=16 on Lift-UR5e (all p<.001); Lift-Kinova3 K=16 is +11 pp (p=.06). Lift-UR5e reaches 97% at K=4, against 100% for Mirage. Can: no gain (Can-UR5e K=16: −15 pp, p=.011) |
| Main limitation | Only 1 of 50 source demonstrations passes the GR1 feasibility filter, and success is at the floor, so methods cannot be ranked | The push-oriented diagnosis, retrieval and offset logic runs on grasping tasks. Adapter decisions are the evaluators' |
| Details | [Export](../results/benchmark_full_gr1_20261204T194830Z/README.md), [analysis](../results/benchmark_full_gr1_20261204T194830Z/ANALYSIS.md) | [Results](../results/mirage_robosuite_20261210/README.md), [stage analysis](../results/mirage_robosuite_20261210/stage_analysis/README.md), [integration](../benchmarks/mirage_robosuite/README.md) |

## 1. GR1 full profile

### Setup and parity check

- Code and configuration: The run used the repository code without modification, at the same code hash as the published smoke run. Its `config.json` is identical to `configs/benchmark/full.json`:
  - methods: all 10;
  - K: 0, 1, 2, 4, 8, 16;
  - training seed: 0;
  - states: 50 evaluation, 16 adaptation;
  - updates: 100 initial + 100 per counted rollout;
  - horizon 220, success held for 20 steps.
- Environment parity: The environment was rebuilt on the evaluation host. To check it, the published smoke profile was re-run as [`benchmark_smoke_rebuild2_20261204T193912Z`](../results/benchmark_smoke_rebuild2_20261204T193912Z/README.md).
  - All outcome columns of `metrics.csv` match the published [`benchmark_smoke_20261119T191355Z_1340243`](../results/benchmark_smoke_20261119T191355Z_1340243/README.md) on 20 of 20 rows. This includes successes, errors, tracking, updates, anchors, contact and limit indicators, checkpoint SHA-256 digests, evaluation cache keys and source demonstrations.
  - Only the CUDA timing columns differ.
  - An earlier attempt (`benchmark_smoke_rebuild_…`) stopped after 2 s during state-bank preparation, before any rollout, and is not used.
- Run size: 8 h on one RTX 4090; 128 counted adaptation rollouts and 2,000 evaluation episodes, with none started but unfinished.

### Results

All 60 checkpoints score 0/50 (Wilson 95% CI [0, 0.071]). The mean final plate XY error to the goal is the only graded signal.

| Method | K=0 | K=1 | K=2 | K=4 | K=8 | K=16 |
| --- | --- | --- | --- | --- | --- | --- |
| `pretrained` (no adaptation) | 25.90 cm | 25.90 | 25.90 | 25.90 | 25.90 | 25.90 |
| `fixed_source_train` | 41.07 | 37.77 | 74.40 | 83.01 | 53.76 | 34.80 |
| `selection_only` | identical to `fixed_source_train` | | | | | |
| `retarget_only` | 41.07 | 30.84 | 29.69 | 25.18 | 24.18 | 25.30 |
| `our_full` | 41.07 | 23.26 | 22.81 | 24.62 | 25.31 | 25.35 |
| `random_lora` | 47.65 | 36.48 | 32.78 | 41.63 | 36.33 | 37.39 |
| `cei_inspired` | 25.55 | 25.29 | 25.29 | 25.29 | 25.29 | 25.29 |
| `strap_style` | 53.24 | 28.17 | 47.29 | 54.51 | 52.04 | 82.70 |
| `fert_inspired` | 41.07 | 50.79 | 115.80 | 49.43 | 66.90 | 59.50 |

With the plate left where it settles, the final error is about 25.3 cm: every `cei_inspired` checkpoint and `our_full` at K=8 have a median plate displacement of 6.8 cm and a mean error of 25.3 cm. Errors near this value therefore mean the plate barely moved; larger values mean it moved away from the goal. Per-episode displacements are in the raw evaluation results on the host and were not exported.

What the indicators show ([failure_indicators.csv](../results/benchmark_full_gr1_20261204T194830Z/failure_indicators.csv)):
- Contact: Episodes with almost no plate contact (contact fraction < 0.01) rise with feedback.
  - `our_full`: 4/50 at K=1, then 20, 33 and 40/50 at K = 4, 8 and 16.
  - `retarget_only`: 46/50 at K=16.
  - `fixed_source_train`: 2–6/50 throughout.
  - The feedback methods' small error gains therefore come from leaving the plate near its start, not from pushing it toward the goal.
- Joint limits: A joint-limit violation is logged in most episodes for every method: 28–50 of 50, including 49/50 for `pretrained`.
- Source selection: The GR1 feasibility filter accepts only `demo_5` of the 50 source demonstrations. As a result:
  - `b_feasible_lora`, `fixed_source_train`, `selection_only` and `our_full` all start from the same 45 anchors;
  - `selection_only` never finds a second eligible demonstration, so it adds no data and matches `fixed_source_train` exactly;
  - `our_full` adds data only through its own offset-feasibility check (76 anchors at K=1, 199 at K=16).

### Reading

The full profile does not separate the methods: success is at the floor and the source pool is reduced to one demonstration by the feasibility filter. It shows that the protocol runs end to end at full scale with consistent accounting. It does not test the research claim. A useful next GR1 run would first raise the number of feasible sources and the K=0 success rate above zero.

## 2. Mirage robosuite benchmark

### Why this benchmark

Mirage (cross-painting) is the public cross-embodiment benchmark closest to this repository's setting: robosuite, a Panda source and other arms as targets. It also publishes code, checkpoints and per-task numbers. [docs/02](02-comparison-with-existing-methods.md) lists Mirage as related work without a comparison row; this evaluation supplies measured rows under one shared source policy.

### What was compared

- Mirage, three modes: All use the same SmolVLA source policy. That policy was fine-tuned for 20k steps from the `smolvla_libero` weights on 50 robomimic Panda demonstrations (one camera). It succeeds on the Panda itself on Lift 50/50 and Can 33/50.
  - naive: the policy is run directly on the target;
  - cross-painting: our ROS-free reimplementation;
  - Oracle: the official `mirage` mode without ROS.
- Repository methods, through the benchmark loop: `pretrained`, `b_feasible_lora`, `fixed_source_train` and `our_full`, plus the ablations `random_lora`, `selection_only` and `retarget_only`.
- Two analysis variants, not repository methods:
  - `random_add`: random addition order;
  - `our_full_gated`: no additions after a successful rollout.
- Adapter changes: The pipeline is unchanged apart from an adapter that maps the plate interfaces to the cube or can and uses 3-D object motion. Every change is listed in [ADAPTATION.md](../benchmarks/mirage_robosuite/ADAPTATION.md).

### Key results (success %, 3 seeds × 50 states pooled)

| Cell | Mirage naive / cross-painting / Oracle | `fixed_source_train` K=4 / 16 | `our_full` K=4 / 16 | `selection_only` K=4 / 16 |
| --- | --- | --- | --- | --- |
| Lift-UR5e | 80 / 100 / 100 | 64 / 67 | 97 / 89 | 95 / 97 |
| Lift-Kinova3 | 94 / 100 / 100 | 35 / 51 | 83 / 62 | 76 / 67 |
| Can-UR5e | 14 / 46 / 60 | 37 / 43 | 33 / 29 | 42 / 42 |
| Can-Kinova3 | 18 / 46 / 50 | 14 / 21 | 15 / 29 | 16 / 22 |

The full tables, with all K, Wilson intervals, Fisher tests and the BC-RNN reproduction of Mirage's paper setting, are in the [results README](../results/mirage_robosuite_20261210/README.md).

### Stage analysis

- Main failure: 68–82% of failures are "reached but never grasped". The gripper closes 2–7 cm off the object, mostly on the +x side; Panda demonstrations close within 0.8 cm.
- What drives the Lift gain: Mainly the added source demonstrations with their original labels (`selection_only`). Failure-guided ordering beats random ordering only early, at K=4.
- Corrected labels: The labels from the retargeting stage (lookahead relabeling, contact offsets) cause the late decline:
  - lookahead labels replay correctly only at L=4, but the repository picks L between 2 and 5;
  - the offset search stops at its −1 cm vertical bound in 59% of segments.
- Diagnosis: It has no grasp-failure label, and it diagnoses 161 of 163 successful rollouts as `push_direction_misaligned`.
- Details, proposals and caveats: [stage analysis](../results/mirage_robosuite_20261210/stage_analysis/README.md).

### Limitations (also stated first in the results README)

- The diagnosis, retrieval and offset logic were designed for planar pushing; the Can result cannot separate the idea from this mismatch.
- Adapter choices (object, goal definitions, gripper aperture, single camera, fine-tuned source policy) were made by the evaluators, not the method authors.
- Can is capped by the source policy: Mirage's Oracle reaches only 50–60%.
- The three seeds share one set of 50 evaluation states, and no multiple-comparison correction is applied.
- Mirage rows use a different deployment interface (a simulated Panda in the loop with blocking pose tracking), so the comparison is not episode-identical.

## Not covered

- Stage 2 (task understanding): Not exercised. The VLA track passes a fixed instruction and never calls stage 2, and no human video is available.
- State-based reimplementation: An earlier state-MLP reimplementation by the evaluators is not part of this record, because it is not the repository method.
- Other benchmarks: Shadow (no public code) and MOTIF (incomplete data generation for its robots) were surveyed but not run. Mirage's Square, Stack and Two-Piece tasks were not run.
