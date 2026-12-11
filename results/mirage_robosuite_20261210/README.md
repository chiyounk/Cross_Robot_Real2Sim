# Repo method on the Mirage robosuite benchmark: measured results

Robosuite Lift and PickPlaceCan, source Franka Panda → targets UR5e and Kinova3 (default Robotiq85 gripper). Policy: SmolVLA + LoRA through this repository's benchmark pipeline (`cross_robot_real2sim.benchmark`, commit `b4e1c66`), integrated by the adapter in [`benchmarks/mirage_robosuite/`](../../benchmarks/mirage_robosuite/README.md). Runs finished on 2026-12-08 (main) and 2026-12-09 (ablations). Every number below is a measured count, regenerated from the raw runs by [`tools/export_results.py`](../../benchmarks/mirage_robosuite/tools/export_results.py).

## Limitations

1. Scope: This is an external evaluation on a public benchmark, run by the evaluators. It does not reproduce an experiment of this repository; the repository's own common case is LIBERO plate pushing on a fixed-body GR1.
2. Method–task mismatch: The diagnosis labels, the retrieval score (push direction, rear approach) and the contact-offset search were designed for planar plate pushing. Here they run on grasping tasks with only the integration changes listed in [ADAPTATION.md](../../benchmarks/mirage_robosuite/ADAPTATION.md). The [stage analysis](stage_analysis/README.md) shows concrete consequences:
   - the diagnosis has no grasp-failure label;
   - Lift retrieval windows cover whole episodes;
   - the offset search stops at its −1 cm vertical bound in 59% of segments.

   The Can results therefore cannot separate the idea from this mismatch.
3. Adapter choices are the evaluators', not the authors'. These include the object substituted for the plate, 3-D object motion, the gripper aperture in static renders, the goal definitions, one camera, and our Panda-fine-tuned SmolVLA.
4. Source-policy ceiling: The source policy on the Panda itself succeeds Lift 50/50 and Can 33/50. Mirage's Oracle reaches 50–60% on Can.
5. Statistics: The three training seeds share the same 50 sealed evaluation states, so pooled Wilson intervals and Fisher p-values are optimistic. Many comparisons were made without multiplicity correction; read p ≈ .02–.05 as weak evidence. There is no development bank. Checkpoints are the last weights after predeclared updates, with no selection on evaluation results.
6. Mirage rows use another deployment interface:
   - Mirage keeps the simulated Panda in the loop with blocking pose tracking.
   - The repo methods execute the policy's delta actions directly on the target after K counted target rollouts.
   - Initial states come from the same distribution but are not episode-identical.
   - Our cross-painting is a ROS-free reimplementation ([HOOKS.md](../../benchmarks/mirage_robosuite/mirage/HOOKS.md)).

## Setup

| Item | Value |
| --- | --- |
| Cells | Lift-UR5e, Lift-Kinova3, Can-UR5e, Can-Kinova3 |
| Source data | First 50 robomimic Panda PH demonstrations per task (the same pool for every method) |
| Source policy | `lerobot/smolvla_libero` weights, one camera (`agentview` 256 px) + 8-D state, fine-tuned 20k steps on the Panda demos |
| Repo methods | `pretrained`, `b_feasible_lora`, `fixed_source_train`, `our_full` (main runs); `random_lora`, `selection_only`, `retarget_only` (repo ablations) |
| Analysis variants (not repo methods) | `random_add`, `our_full_gated`; see the adapter README |
| Budgets | K = 0, 1, 2, 4, 8, 16 (main); K = 0, 4, 8, 16 (ablations). 100 initial LoRA updates + 100 per counted rollout |
| Training | LoRA r8/α16, AdamW 1e-4, batch 4; 3 source episodes initially, 2 per feedback round |
| Evaluation | 50 sealed states per run, disjoint from 16 adaptation states; training seeds 0, 1, 2 → 150 episodes per cell/method/K |
| Success | robosuite native success, first occurrence (as in robomimic/Mirage evaluation) |

## Mirage baselines (same SmolVLA source policy; 5 seeds × 10 episodes)

| Cell | Mirage naive | Mirage ROS-free cross-painting | Mirage Oracle |
| --- | --- | --- | --- |
| Lift-UR5e | 40/50 (80%) | 50/50 (100%) | 50/50 (100%) |
| Lift-Kinova3 | 47/50 (94%) | 50/50 (100%) | 50/50 (100%) |
| Can-UR5e | 7/50 (14%) | 23/50 (46%) | 30/50 (60%) |
| Can-Kinova3 | 9/50 (18%) | 23/50 (46%) | 25/50 (50%) |

## Repo methods (success %, 3 seeds × 50 states pooled)

| Cell | Method | K=0 | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|---|---|---|
| Lift-UR5e | `pretrained` | 30 | 30 | 30 | 30 | 30 | 30 |
| Lift-UR5e | `b_feasible_lora` | 32 | 32 | 32 | 32 | 32 | 32 |
| Lift-UR5e | `fixed_source_train` | 32 | 46 | 55 | 64 | 65 | 67 |
| Lift-UR5e | `our_full` | 32 | 53 | 81 | 97 | 94 | 89 |
| Lift-Kinova3 | `pretrained` | 4 | 4 | 4 | 4 | 4 | 4 |
| Lift-Kinova3 | `b_feasible_lora` | 9 | 9 | 9 | 9 | 9 | 9 |
| Lift-Kinova3 | `fixed_source_train` | 9 | 14 | 19 | 35 | 40 | 51 |
| Lift-Kinova3 | `our_full` | 9 | 39 | 53 | 83 | 79 | 62 |
| Can-UR5e | `pretrained` | 0 | 0 | 0 | 0 | 0 | 0 |
| Can-UR5e | `b_feasible_lora` | 13 | 13 | 13 | 13 | 13 | 13 |
| Can-UR5e | `fixed_source_train` | 13 | 31 | 37 | 37 | 38 | 43 |
| Can-UR5e | `our_full` | 13 | 28 | 35 | 33 | 34 | 29 |
| Can-Kinova3 | `pretrained` | 0 | 0 | 0 | 0 | 0 | 0 |
| Can-Kinova3 | `b_feasible_lora` | 7 | 7 | 7 | 7 | 7 | 7 |
| Can-Kinova3 | `fixed_source_train` | 7 | 11 | 16 | 14 | 17 | 21 |
| Can-Kinova3 | `our_full` | 7 | 10 | 15 | 15 | 20 | 29 |

`pretrained` is the source policy executed directly on the target through the repo rollout, starting from the repo's calibrated shared initial TCP. Per-seed counts and Wilson intervals are in [pooled.csv](pooled.csv).

### `our_full` − `fixed_source_train` (same updates and counted rollouts; pooled, two-sided Fisher exact)

| Cell | K=1 | K=2 | K=4 | K=8 | K=16 |
|---|---|---|---|---|---|
| Lift-UR5e | +7 pp (p=.25) | +25 (p<.001) | +33 (p<.001) | +29 (p<.001) | +22 (p<.001) |
| Lift-Kinova3 | +25 (p<.001) | +34 (p<.001) | +47 (p<.001) | +39 (p<.001) | +11 (p=.06) |
| Can-UR5e | −3 (p=.61) | −2 (p=.81) | −5 (p=.47) | −4 (p=.55) | −15 (p=.011) |
| Can-Kinova3 | −1 (p=.85) | −1 (p=.87) | +1 (p=1) | +3 (p=.55) | +7 (p=.18) |

### Ablations (success %, K = 4 / 8 / 16)

| Method | Lift-UR5e | Lift-Kinova3 | Can-UR5e | Can-Kinova3 |
|---|---|---|---|---|
| `fixed_source_train` (no new data) | 64 / 65 / 67 | 35 / 40 / 51 | 37 / 38 / 43 | 14 / 17 / 21 |
| `random_lora` (random initial sources) | 79 / 79 / 81 | 44 / 43 / 47 | 24 / 35 / 29 | 14 / 19 / 18 |
| `selection_only` (failure-guided retrieval, original labels) | 95 / 97 / 97 | 76 / 72 / 67 | 42 / 38 / 42 | 16 / 19 / 22 |
| `random_add` (random additions, original labels; control) | 86 / 97 / 98 | 61 / 61 / 75 | 35 / 40 / 39 | 15 / 22 / 23 |
| `retarget_only` (initial sources, corrected labels) | 77 / 69 / 77 | 60 / 74 / 76 | 25 / 27 / 27 | 9 / 8 / 10 |
| `our_full` | 97 / 94 / 89 | 83 / 79 / 62 | 33 / 34 / 29 | 15 / 20 / 29 |
| `our_full_gated` (variant) | 93 / 93 / 95 | 66 / 71 / 75 | 35 / 35 / 35 | 19 / 21 / 21 |

The ablation runs retrain their own K=0 checkpoints. Their K=0 success is:

| Cell | Ablation methods at K=0 | `random_lora` at K=0 |
|---|---|---|
| Lift-UR5e | 35% | 51% |
| Lift-Kinova3 | 5–7% | 16% |
| Can-UR5e | 13–14% | 15% |
| Can-Kinova3 | 6% | 9% |

All predeclared pairs with Fisher p-values are in [comparisons.csv](comparisons.csv).

### Reading

1. Lift: `our_full` clearly beats matched-update training on all three seeds. Lift-UR5e reaches the Mirage level at K=4 (97% vs 100%).
   - Most of the gain comes from adding retrieved source demonstrations with their original labels. `selection_only` scores 95–97% on Lift-UR5e.
   - Failure-guided ranking beats random additions only early (K=4: +9 pp, p=.009 on UR5e; +15 pp, p=.006 on Kinova3). The two are equal by K=16, by which point 35 of the 50 source demonstrations are in use.
2. Can: No variant beats matched-update training. `our_full` is 15 pp below it at K=16 on UR5e, below Mirage cross-painting and Oracle, and above Mirage naive.
3. Late decline: `our_full` declines after K=4–8 on Lift-Kinova3 (83 → 62%) and Can-UR5e (35 → 29%).
   - At K=16 it is below `selection_only` on Lift-UR5e (−8 pp, p=.009) and Can-UR5e (−13 pp, p=.022).
   - The same retrieval with original labels does not decline, which points to the corrected labels; see the stage analysis.

## Released BC-RNN checkpoints: Mirage reproduction (5 seeds × 10 episodes)

| Cell | naive | ROS-free cross-painting (3×3 dilation) | Oracle (official `mirage` mode) | Paper, default gripper: naive / Mirage / Oracle |
| --- | --- | --- | --- | --- |
| Lift-UR5e | 0/50 | 48/50 | 48/50 | 0 / 76 / 98% |
| Lift-Kinova3 | 1/50 | 49/50 | 49/50 | 1 / 72 / 97% |
| Can-UR5e | 2/50 | 10/50 (no dilation: 20/50) | 22/50 | 1 / 48 / 56% |
| Can-Kinova3 | 0/50 | 9/50 | 15/50 | 2 / 32 / 44% |

## Files

| File | Contents |
| --- | --- |
| [metrics.csv](metrics.csv) | One row per evaluated checkpoint: run, training seed, method, K, actual K, successes, Wilson interval, mean final and best goal error, updates, source demonstrations, anchors, checkpoint digest |
| [pooled.csv](pooled.csv) | Per cell, method and K, pooled over seeds, with per-seed counts |
| [comparisons.csv](comparisons.csv) | Predeclared method pairs on shared seeds, difference and two-sided Fisher exact p |
| [mirage_baselines.csv](mirage_baselines.csv) | Mirage naive / cross-painting / Oracle and the Panda source policy, per seed, for SmolVLA and the released BC-RNN checkpoints |
| `run_records/<cell>_s<seed>[_A\|_B]/` | Per run: config, protocol (code, state and data hashes), state manifest, source-pool feasibility audit, interaction counts by role, initial selections and every feedback record (diagnosis, ranking, chosen sources, offsets) |
| [stage_analysis/](stage_analysis/README.md) | What works and what fails at each stage: failure taxonomy, label replay, offset search, retrieval, data composition |

Raw trajectories, state arrays, generated training data, adapters and videos stay on the evaluation host. Paths inside the copied provenance JSON refer to that host.
