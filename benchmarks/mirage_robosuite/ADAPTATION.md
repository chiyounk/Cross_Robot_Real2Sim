# Repo method on the Mirage robosuite benchmark: what is reused and what was adapted

Goal: run Cross_Robot_Real2Sim's own benchmark pipeline (`src/cross_robot_real2sim/benchmark`, repo `scripts/`)
on Mirage's robosuite cells. The cells are Lift and PickPlaceCan. The source is a Panda; the targets are UR5e and
Kinova3, each with its default Robotiq85 gripper, as in Mirage's runs. The source policy is the SmolVLA used for the
SmolVLA re-measurement of the Mirage baselines.

## Reused unchanged (imported from the repo, not copied)
- `experiment.adapt` runs the whole method loop:
  - initial selection, then static generation, then 100 LoRA updates;
  - then K target rollouts, each followed by `diagnose`, feedback, `combine`, and 100 updates;
  - checkpoint records at the budgets.
- `learning.train` with these settings:
  - LoRA r=8, alpha=16, on the expert q/v projections and the action in/out projections; 334,592 trainable parameters;
  - AdamW at 1e-4, batch size 4;
  - half-old/half-new sampling;
  - optimizer state carried over between updates.
- `evaluation.evaluate`: sealed evaluation, with an identical-weights cache.
- `core`: METHODS, Ledger (budget cap; an episode is counted before its first `env.step`), and `validate`.
- `data.SourcePool.inspect / initial / generate`:
  - a 4-pose IK and collision feasibility filter;
  - shortest-demo plus farthest-start initial selection;
  - static source-to-target IK and rendering, with no target physics;
  - lookahead relabelling from response gain;
  - out-of-episode and infeasible label masks;
  - at least 20 anchors.
- `vla_feedback_processing._optimize_offset / _blend`: candidate offsets of at most 2 cm, at most 1 cm vertically, and a static contact objective.
- `vla_feedback_rollouts.diagnose / _aggregate / _contact_measurement`.
- `vla_pilot_processing.ik / copy_scene / canonical_state / unintended_contacts / restore / dataset_pose / camera_calibration`.
- Supervision comes only from the source. Target rollouts are diagnostics only; their actions are never used as labels.

## Adapted for the task and embodiment
| Item | Repo (LIBERO plate → GR1) | Here | Why |
|---|---|---|---|
| Simulator | LIBERO, robosuite (repo .venv) | Mirage fork robosuite 1.4.1, MuJoCo 2.3.2, robomimic `env_meta` (OSC_POSE, 20 Hz) | Same physics as the Mirage baselines |
| Source pool | 50 LIBERO-goal demos | First 50 robomimic Panda PH demos; XML via `env.edit_model_xml` | Same role: the source policy's own training demos |
| Manipulated object | plate | Lift: `cube_main`; Can: `Can_main` (contact geoms by prefix) | Task object |
| Goal | stove front region | Lift: 4 cm above the table over the initial cube xy, plus a 1 cm margin (native success threshold); Can: target bin centre | Task goal |
| Source features | planar (xy) plate motion | 3-D object motion (onset, offset, direction, displacement, approach) | Lifting and transport are not planar |
| Retrieval direction | mean remaining goal vector, xy | Mean remaining goal vector, 3-D (same ranking formula) | Same reason |
| Offset candidates | along/across the xy goal direction | Same; along/across collapse to 0 when the horizontal remaining motion is under 5 mm (Lift) | No planar direction exists for pure lifting |
| Rollout alignment and response gain | xy | 3-D | Same reason |
| Success | 20-step stable success | First success (`success_hold_steps=1`) | Matches the robomimic/Mirage evaluation |
| Policy checkpoint | `lerobot/smolvla_libero` | SmolVLA fine-tuned on Panda robomimic data (agentview only, 8-D state) | Same source policy as the Mirage re-measurement |
| InputContract | LIBERO normalizer, 2 cameras, 180° rotation | Source checkpoint normalizer, agentview only, vertical flip | robomimic images are `sim.render` flipped vertically (verified pixel-exact); contract output matches LeRobot's official preprocessor to bf16 rounding |
| Gripper in static renders | gripper held open | Source pad gap mapped to the nearest calibrated target Robotiq85 configuration | Grasping tasks: the image and state must show the gripper closed on the object. Applied to every method alike |
| Continuous joints (Kinova3) | n/a | IK uses ±2π for joints whose MuJoCo range is the (0,0) placeholder | The repo IK otherwise pins those joints at 0 |
| `mj_geomDistance` | MuJoCo ≥ 3.2 | Shim based on the contact margin | MuJoCo 2.3.2 has no such function |
| State banks | LIBERO BDDL sampler; arm set to the calibrated shared initial TCP | Native robosuite object placement; arm set to the calibrated shared initial TCP (IK of source demo_5 frame 0), exactly as the repo does; 16 adaptation and 50 evaluation states, disjoint seeds | Same object distribution as the Mirage evaluation; Mirage also drives the target to the source's initial pose |

## Checks performed
- On the Panda, `canonical_state` reproduces the training state (eef_pos, axis-angle, gripper_qpos) to within 1e-4.
- The InputContract batch matches the LeRobot pre-processor output to within 0.002 (bf16 rounding).
- The Panda smoke test passed 6/6 for `pretrained` on Lift.
- Generated target anchors were inspected visually: the UR5e/Robotiq85 sits at the source grasp pose, with the gripper closed on the cube.

## Invalidated runs (kept in `xr2s_runs/_failed`)
- `*_oom_*`: these crashed from GPU memory exhaustion while running beside 6 Mirage jobs. Following the repo rule, they are never resumed.
- `*_initpose_bug_*`: these were made by a first adapter version that left the target arm at robosuite's default joint
  configuration instead of the repo's calibrated shared initial TCP.
  - The UR5e then started 12 cm behind and 3 cm below the Panda's start; the Kinova3 started 5.5 cm below it.
  - Direct execution scored 8% on UR5e-Lift and 42% on Kinova3-Lift.
  - When Panda demo actions were replayed open loop on both targets from the matched start, they succeeded 4/4. Arm dynamics were therefore not the cause.
  - Fixed on 2026-12-07; all cells were re-run.

## Difference from the Mirage protocol
- Mirage keeps the Panda source policy in the loop.
  - The target tracks the source end-effector pose with blocking absolute-pose control.
  - The policy sees a cross-painted, or naive, target image, together with the Panda's proprioception.
- The repo method executes the policy's delta OSC actions directly on the target robot.
  - It adapts the policy with at most K counted target rollouts, using source-derived supervision only.
- These are different deployment interfaces. The tables report them side by side on the same task cells and the same
  reset distribution. The evaluation initial states are not identical episode by episode.

## Analysis variants and traces (added 2026-12-09, stage analysis; runs in `xr2s_abl/`)
These are not repo methods. They are registered in `xb_adapter.XB_VARIANTS` so that the repo's own
`experiment.adapt` loop runs them unchanged; the only difference is applied in `SourcePool.retrieve_geometry`, keyed by
the method name of the current rollout (`CTX["current_method"]`).

| Variant | Repo branch it reuses | Only difference | Question |
|---|---|---|---|
| `random_add` | `selection_only` (legacy labels, `inspect` feasibility) | unused sources taken in a seeded random order instead of the failure-guided ranking | does failure guidance beat "just more source data"? |
| `our_full_gated` | `our_full` | after a successful adaptation rollout no new source data is added (the scheduled 100 updates still run on the existing data) | does feedback after success cause the late-K decline? |

The repo ablations `selection_only`, `retarget_only` and `random_lora` are run unchanged.
- `XB_EVAL_TRACE=1` additionally writes `trace.json.gz` (per-step trace) for evaluation episodes. No method reads it.
- Trace rows now also carry `gripper` (the last two canonical-state values). Nothing reads it except the analysis.
- These runs use budgets `[0, 4, 8, 16]` (adaptation still runs all 16 rollouts) to fit the GPU time. Seeds, states and
  every other setting are the same as `xr2s_runs`; the evaluation state bank is identical (same `state_seed`).
- Analysis code (outside this hashed folder) lives in `../analysis/`. `xb_reeval.py` re-evaluates frozen `xr2s_runs`
  checkpoints with traces into `analysis/reeval/`, with its own ledger; the sealed run folders are only read.
