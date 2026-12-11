# Stage analysis: what works and what fails in `our_full` on the Mirage cells

This page analyzes the runs in [the parent folder](../README.md): Lift and Can, Panda → UR5e / Kinova3, SmolVLA + LoRA through the repository pipeline. It asks which stage of the method helps, which hurts, and why. The tables in this folder are produced by [`export_stage_tables.py`](../../../benchmarks/mirage_robosuite/analysis/export_stage_tables.py) from the analysis scripts in [`benchmarks/mirage_robosuite/analysis/`](../../../benchmarks/mirage_robosuite/analysis/).

## Summary

The dominant failure is grasp placement, and no stage of the method addresses it directly.

- 68–82% of failures are "reached the object but never grasped it".
- At the moment the gripper first closes, the TCP sits 2–7 cm from the object, mostly on the +x side (away from the robot base). Panda source demonstrations close within 0.7–0.8 cm.
- On Can, no variant beats training on the initial sources without new data.

| Stage | What works | What fails | Evidence |
| --- | --- | --- | --- |
| 1. Source selection | All 50 demonstrations pass the feasibility filter on Lift and Can-UR5e | The initial rule is not consistently better than random selection (−13 to −15 pp on Lift-UR5e, +13 to +14 pp on Can-UR5e). On Can-Kinova3 the episode-level filter rejects 36 demonstrations, 28 of which replay successfully | `random_lora`, label replay |
| 2. Task understanding | n/a | Not exercised: the instruction and goal are fixed inputs, and the VLA track never calls stage 2 | n/a |
| 3. Retargeting | The original Panda action labels replay successfully on the target (Lift 49–50/50, Can 46 and 37/50) | Lookahead relabeling only works at L=4, yet L varies from 2 to 5. The offset search stops at its −1 cm bound in 59% of segments. Corrected labels bring no early gain and a late decline | Label replay, `our_full` vs `selection_only`, `retarget_only` |
| 4. Policy learning | On Lift, adding source demonstrations alone gives +16 to +41 pp, the largest effect measured | On Can, extra data has no effect | `selection_only` vs `fixed_source_train` |
| 5. Failure analysis | Failure-guided ranking speeds up Lift early (K=4: +9 and +15 pp over random order) | Equal to random order by K=16 and on Can. The diagnosis vocabulary is for pushing: it cannot name a grasp failure, and data is added after successful rollouts too | `random_add`, diagnosis cross-table |
| Variant: stop adding after success | Softens the late decline on Lift-Kinova3 (K=16: +13 pp) | Same cell is −17 pp at K=4; no effect elsewhere | `our_full_gated` |

## What was done

| Strand | New runs | Size | Question |
| --- | --- | --- | --- |
| A. Existing logs | None | 384 adaptation rollouts with trajectories, 192 feedback records, 361 offset searches, training losses | Failure shapes; how diagnosis, retrieval, offsets and data composition behaved |
| B. Re-evaluation with trajectories | Re-ran 6 existing checkpoints (`pretrained`, K=0, `fixed_source_train` K4/K16, `our_full` K4/K16) | 4 cells × 50 sealed states, seed 0 = 1,200 episodes | Where in the episode failures happen; grasp placement error |
| C. Label replay | Policy-free execution of training labels in the target physics | 50 demonstrations × 5 label types × 4 cells = 1,000 episodes | Are the stage-3 labels executable on the target? |
| D. Ablations | 24 runs (4 cells × 3 seeds × 2 groups) | 10,800 trajectory-logged evaluation episodes | Contribution of each stage |

Re-evaluation B reproduced the sealed evaluation episode by episode: the same checkpoints, states and inference seed gave identical outcomes on all 1,200 episodes (`agreement` column).

### Failure taxonomy (thresholds fixed before inspecting results)

| Class | Definition |
| --- | --- |
| `reach_fail` | A gripper pad never came within 1 cm of the object |
| `near_no_grasp` | Reached, but both fingers were in contact simultaneously for fewer than 3 steps |
| `grasp_no_lift` | Grasped, but the object rose less than 1 cm (Lift) or 3 cm (Can) |
| `lift_lost` | Lift only: raised, then lost before the success height |
| `drop_in_transit` / `release_near_bin` / `held_at_timeout` | Can only: dropped while carrying / released near the bin without success / still holding at timeout |

The classes are assigned in that order; the first that applies wins. As a check of the grasp detector, 162 of the 163 successful adaptation rollouts have a detected grasp.

Grasp placement error is the median, over episodes, of the xy distance between the TCP and the object at the first gripper close.

## Where failures happen

| Class | Re-evaluation failures (B), n=745 | Adaptation-rollout failures (A), n=221 |
| --- | --- | --- |
| `near_no_grasp` | 508 (68%) | 181 (82%) |
| `reach_fail` | 159 (21%; mostly `pretrained` and K=0) | 21 |
| `drop_in_transit` | 34 | 12 |
| `lift_lost` | 28 | 4 |
| `grasp_no_lift` | 14 | 2 |
| `release_near_bin` | 2 | 1 |

### Grasp placement error at first close (seed 0; successes out of 50 in parentheses)

| Cell | pretrained | K=0 | fixed K4 | our_full K4 | fixed K16 | our_full K16 |
| --- | --- | --- | --- | --- | --- | --- |
| Lift-UR5e | 4.0 cm (14) | 3.3 (13) | 2.3 (38) | 1.7 (50) | 2.3 (37) | 2.1 (47) |
| Lift-Kinova3 | 4.7 (2) | 3.7 (4) | 2.8 (21) | 1.9 (42) | 2.4 (25) | 2.6 (35) |
| Can-UR5e | 7.7 (0) | 4.5 (8) | 3.4 (21) | 3.1 (17) | 2.9 (23) | 3.8 (13) |
| Can-Kinova3 | 9.7 (0) | 6.9 (3) | 4.5 (9) | 4.3 (9) | 4.6 (10) | 3.7 (14) |

- Successful episodes close at 1.5–3 cm and failures at 3–5 cm; `pretrained` Can failures close at 7–10 cm.
- Most of the error is a +x bias: +5.8 to +7.2 cm for `pretrained` on Can, +1 to +2.5 cm after adaptation on Lift. Success rate tracks this error closely.
- Two alternative causes were ruled out:
  - the TCP definition, since the grip site and pad centre differ by 1 mm horizontally and 4–8 mm vertically;
  - arm response, since the per-step response gain is 0.25 for Panda, 0.24 for UR5e and 0.21–0.22 for Kinova3.
- A visual cause (target-robot appearance) is therefore the leading hypothesis. Mirage's appearance-removing modes lift SmolVLA on Can from 14–18% to 46–60%, which is consistent with it. The hypothesis has not been tested directly.

## Stage by stage

### 1. Source selection

Initial rule vs random initial sources (`random_lora` − `fixed_source_train`, pooled over 3 seeds):

| Cell | Difference | p |
| --- | --- | --- |
| Lift-UR5e | Random is better by 13–15 pp (K=0: 51% vs 32%) | < .02 |
| Can-UR5e | The rule is better by 13–14 pp (K=4 and K=16) | ≈ .02 |
| Lift-Kinova3, Can-Kinova3 | No difference | n/a |

The rule's effect changes sign across cells, so it gives no consistent advantage.

Episode-level filter on Can-Kinova3:
- 36 demonstrations fail the position or orientation tolerance at the last probe frame, the release pose over the bin.
- This leaves 14 candidates. Feedback rounds then produce no new data in 9 of 48 rounds, and `selection_only` exhausts its candidates after 6 rounds.
- Yet in label replay ([label_replay.csv](label_replay.csv)), 28 of the 36 rejected demonstrations succeed, against 9 of the 14 accepted ones.
- The generator already applies a per-frame validity mask, so whole-episode rejection discards usable data.

How retrieval scores behave ([retrieval_rankings.csv](retrieval_rankings.csv)):
- On Lift, object-motion onset is detected at frame 1, so every retrieval window is the whole episode. The score is set almost entirely by the direction-alignment term.
- On Can, the score is set mostly by object displacement, and the window covers about 75% of the episode.
- Two demonstrations are added per round and never repeated. By K=16, 35 of the 50 demonstrations are in use on every Lift and Can-UR5e run, so retrieval changes the order of additions but not their final set.

### 2. Task understanding

Nothing to measure. The VLA track passes a fixed instruction ("lift the red cube", "pick up the can and place it in the bin") to SmolVLA. The goal point used by diagnosis is computed from the simulator: table + 5 cm above the initial cube position for Lift, and the assigned bin centre for Can. No benchmark in this repository has run the video path of stage 2.

### 3. Retargeting

Label replay: Each demonstration's labels are executed open-loop on the target in physics, from the demonstration's own initial state, with no policy.

| Labels | Lift-UR5e | Lift-Kinova3 | Can-UR5e | Can-Kinova3 |
| --- | --- | --- | --- | --- |
| Original Panda actions | 49/50 | 50/50 | 46/50 | 37/50 |
| Lookahead L=2 | 0 | 0 | 0 | 0 |
| Lookahead L=3 | 1 | 2 | 0 | 0 |
| Lookahead L=4 | 50 | 50 | 41 | 28 |
| Lookahead L=5 | 16 | 34 | 5 | 8 |

- Static IK plus rendering is sound: from the same start, the original labels work on the target.
- Lookahead relabeling is extremely sensitive to L.
  - The arm's measured response gain (≈0.25) implies L≈4.
  - The repository instead sets L from the *object's* response gain, so L changes from round to round.
  - L used by `our_full` up to K=16 (48 rounds per cell over 3 seeds):

    | Cell | L=5 | L=4 | L=3 | L=2 |
    | --- | --- | --- | --- | --- |
    | Lift-UR5e | 24 | 12 | 6 | 6 |
    | Can-UR5e | 14 | 30 | 3 | 1 |

  - The per-round values are in [training_data_composition.csv](training_data_composition.csv).

Offset search ([offset_search.csv](offset_search.csv)):
- 213 of 361 feedback segments (59%) stop at the −1 cm vertical bound.
- The objective scores three poses in the contact window. On grasping tasks one of them is an approach or retreat pose about 16 cm from the object, so moving lower always lowers the cost.
- This changed the grasp height (TCP z − object z at first close, in episodes where the pads come within 3 cm):
  - Can-Kinova3: `fixed_source_train` 2.6 / 2.9 cm at K4 / K16, `our_full` 0.9 / 1.1 cm.
  - Can-UR5e: no difference (1.6–1.9 cm).

Ablation evidence (`our_full` vs `selection_only`: the same retrieval, corrected vs original labels):

| | Lift-UR5e | Lift-Kinova3 | Can-UR5e | Can-Kinova3 |
| --- | --- | --- | --- | --- |
| K=4 | +1 pp | +7 | −9 | −1 |
| K=16 | −8 (p=.009) | −5 | −13 (p=.022) | +7 |

Corrected labels give no significant early gain and lose late.

`retarget_only` (the same initial demonstrations, regenerated with corrected labels) splits by task:
- Lift: +3 to +34 pp over `fixed_source_train`; on Kinova3, p<.001 at K=4, 8 and 16.
- Can: −5 to −17 pp; 4 of 6 comparisons have p<.05.
- On Can-Kinova3, drops in transit rise to 17%, against 2–6% for methods with original labels. This matches the lower grasp height.

### 4. Policy learning

- Adding source data is the largest effect on Lift:
  - `selection_only` − `fixed_source_train` is +30 to +32 pp on Lift-UR5e and +16 to +41 pp on Lift-Kinova3 (all p<.01).
  - On Can the difference is −1 to +5 pp: more data does not fix grasp placement.
- Training data composition:
  - Feedback data makes up 69–75% of `our_full`'s anchors at K=4 and 86–92% at K=16.
  - Each update samples 2 items from older data and 2 from the newest batch, so training is weighted toward the latest round. This weighting was not tested separately.
- Training loss:
  - `our_full` (0.04–0.06) is higher than `fixed_source_train` (0.016–0.03), but `selection_only` is similar to `our_full`.
  - The gap therefore reflects new data entering, not label inconsistency.

### 5. Failure analysis and retrieval

Diagnosis vocabulary: Only two labels ever appear: `insufficient_plate_contact` and `push_direction_misaligned`. Counts of the observed class against the diagnosis, from [adaptation_rollouts.csv](adaptation_rollouts.csv):

| Observed class | Diagnosis |
| --- | --- |
| `near_no_grasp` (181) | insufficient contact 138, direction misaligned 43 |
| `reach_fail` (21) | insufficient contact 21 |
| `drop_in_transit` (12) | direction misaligned 9, insufficient contact 3 |
| success (163) | direction misaligned 161 |

- Successful rollouts are also diagnosed as failures, and data is added after them (43 of 48 rounds on Lift-UR5e).
- Retrieval ranks by alignment with the remaining object-to-goal direction only. Consecutive rounds share 4–9 of their top 10; the order barely changes apart from removing used demonstrations.

Failure-guided vs random order (`selection_only` − `random_add`: same amount of data, same labels):

| Cell | K=4 | K=8 | K=16 |
| --- | --- | --- | --- |
| Lift-UR5e | +9 pp (p=.009) | 0 | −1 |
| Lift-Kinova3 | +15 pp (p=.006) | +11 (p=.05) | −9 (p=.13) |
| Can-UR5e | +7 | −2 | +3 |
| Can-Kinova3 | +1 | −3 | −1 |

The ranking front-loads demonstrations that moved the object far toward the goal. The early gain looks like a demonstration-quality effect rather than a response to the observed failure.

Stop adding after success (`our_full_gated` − `our_full`):
- Lift-Kinova3: −17 pp at K=4 (p=.001), +13 pp at K=16 (p=.018).
- Other cells: no significant difference.
- `selection_only`, with original labels, is both fast and stable on Lift-UR5e (95/97/97%). The late decline is therefore attributed mainly to the corrected labels, not to adding data after successes.

### Failure classes at K=16 (pooled over 3 seeds, %)

From [failure_types_ablation_runs.csv](failure_types_ablation_runs.csv); 10 of 10,800 episodes could not be matched to a budget and are left out.

| Cell | Method | Success | Reach fail | No grasp | Grasp, no lift | Lost / dropped |
| --- | --- | --- | --- | --- | --- | --- |
| Can-UR5e | `selection_only` | 42 | 0 | 49 | 2 | 7 |
| Can-UR5e | `random_add` | 39 | 4 | 41 | 3 | 13 |
| Can-UR5e | `retarget_only` | 27 | 3 | 64 | 1 | 5 |
| Can-UR5e | `our_full_gated` | 35 | 2 | 49 | 3 | 12 |
| Can-Kinova3 | `selection_only` | 22 | 11 | 62 | 0 | 6 |
| Can-Kinova3 | `retarget_only` | 10 | 10 | 61 | 1 | 18 |
| Lift-Kinova3 | `selection_only` | 67 | 0 | 26 | 2 | 5 |
| Lift-Kinova3 | `random_lora` | 47 | 0 | 50 | 1 | 1 |

## Proposals (ordered by strength of evidence)

1. Use the original Panda labels for feedback data, or derive the lookahead from the arm response so that L=4. Restrict the offset objective to source frames where the gripper is closed and in contact. Evidence: label replay, `our_full` vs `selection_only`, and the Can results of `retarget_only`.
2. Add a grasp-aware diagnosis and recovery data:
   - Detect the phase that fails: approach, grasp, lift, carry or release. The key signal is the gripper–object offset at close.
   - Render states displaced by the measured offset and label them back toward the source grasp pose. This keeps training on source data only.
   - This targets the dominant failure, and Can has the most headroom.
3. Redesign stage 1: Keep per-frame masks instead of rejecting whole episodes (Can-Kinova3 candidates: 14 → up to 42). Test other initial-selection criteria, such as replay success or coverage of the initial-state distribution.
4. Address the visual gap, for example with robot masking or appearance augmentation in the generated data.
5. Do not adopt success gating as is; revisit it after proposal 1.

## Caveats

- The trajectory-based analyses (re-evaluation, placement error, grasp height) cover seed 0 only. The ablation success rates cover 3 seeds.
- The seeds share the same 50 evaluation states, and many comparisons were made without correction. Treat p ≈ .02–.05 as weak evidence.
- Ablation runs have the same object layouts and scene XML as the main runs. The initial arm pose differs by at most 2–3 mm because the calibration IK is re-solved, which is the same as the variation between existing seeds.
- `random_add` and `our_full_gated` are analysis variants, not repository methods. They run the repository loop unchanged except for the retrieval order and the add-after-success gate ([ADAPTATION.md](../../../benchmarks/mirage_robosuite/ADAPTATION.md)).
- The visual explanation of the +x bias is inferred by excluding alternatives, not tested.
- Not tested: the effect of the newest-batch sampling weight, and training with L fixed at 4.
