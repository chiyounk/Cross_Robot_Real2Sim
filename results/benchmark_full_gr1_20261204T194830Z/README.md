# Fixed-GR1 cross-embodiment adaptation benchmark: measured results

Profile: **full**. These are measured runs, not assumed performance. Training seeds: [0]. Requested budgets: [0, 1, 2, 4, 8, 16]. Evaluation starts requested per checkpoint: 50.

All adaptation checkpoints are frozen before final evaluation. No final-evaluation observation, success, error or seed-specific result is supplied to source selection, retargeting, training, checkpoint selection or tuning. Development rollout budget is0; checkpoints are the last weights after a fixed training schedule. Primary success requires the native On predicate for20 consecutive20Hz control steps, matching the earlier protocol; final-step native predicate is also logged.

State banks use distinct native LIBERO initial placements, not repetitions of the two old scenes. The plate placement range is narrow (2cm by2cm), so this is in-distribution evaluation, not broad OOD or physical-robot generalization.

Actual physical interaction counts: {'adaptation': 128, 'development': 0, 'evaluation': 2000, 'smoke': 0, 'started_but_no_finished': 0}. Cached results of identical checkpoints are references to the same trials, not additional episodes. Static IK/rendering contributes0 B rollouts.

## Measured checkpoints

| Method | Seed | Allowed K | Actual K | Evaluation n | Success | 95% CI | Mean XY error | Updates | Anchors |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Pretrained SmolVLA | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 25.90cm | 0 | 0 |
| Pretrained SmolVLA | 0 | 1 | 0 | 50 | 0/50 | [0.000,0.071] | 25.90cm | 0 | 0 |
| Pretrained SmolVLA | 0 | 2 | 0 | 50 | 0/50 | [0.000,0.071] | 25.90cm | 0 | 0 |
| Pretrained SmolVLA | 0 | 4 | 0 | 50 | 0/50 | [0.000,0.071] | 25.90cm | 0 | 0 |
| Pretrained SmolVLA | 0 | 8 | 0 | 50 | 0/50 | [0.000,0.071] | 25.90cm | 0 | 0 |
| Pretrained SmolVLA | 0 | 16 | 0 | 50 | 0/50 | [0.000,0.071] | 25.90cm | 0 | 0 |
| Random source + LoRA | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 47.65cm | 100 | 81 |
| Random source + LoRA | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 36.48cm | 200 | 81 |
| Random source + LoRA | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 32.78cm | 300 | 81 |
| Random source + LoRA | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 41.63cm | 500 | 81 |
| Random source + LoRA | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 36.33cm | 900 | 81 |
| Random source + LoRA | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 37.39cm | 1700 | 81 |
| B-feasible source + LoRA (frozen after K=0) | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| B-feasible source + LoRA (frozen after K=0) | 0 | 1 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| B-feasible source + LoRA (frozen after K=0) | 0 | 2 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| B-feasible source + LoRA (frozen after K=0) | 0 | 4 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| B-feasible source + LoRA (frozen after K=0) | 0 | 8 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| B-feasible source + LoRA (frozen after K=0) | 0 | 16 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| Fixed-source additional LoRA | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| Fixed-source additional LoRA | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 37.77cm | 200 | 45 |
| Fixed-source additional LoRA | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 74.40cm | 300 | 45 |
| Fixed-source additional LoRA | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 83.01cm | 500 | 45 |
| Fixed-source additional LoRA | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 53.76cm | 900 | 45 |
| Fixed-source additional LoRA | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 34.80cm | 1700 | 45 |
| Failure-guided selection only | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| Failure-guided selection only | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 37.77cm | 200 | 45 |
| Failure-guided selection only | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 74.40cm | 300 | 45 |
| Failure-guided selection only | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 83.01cm | 500 | 45 |
| Failure-guided selection only | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 53.76cm | 900 | 45 |
| Failure-guided selection only | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 34.80cm | 1700 | 45 |
| Failure-guided retargeting only | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| Failure-guided retargeting only | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 30.84cm | 200 | 96 |
| Failure-guided retargeting only | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 29.69cm | 300 | 146 |
| Failure-guided retargeting only | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 25.18cm | 500 | 241 |
| Failure-guided retargeting only | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 24.18cm | 900 | 446 |
| Failure-guided retargeting only | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 25.30cm | 1700 | 829 |
| CEI-inspired geometry alignment | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 25.55cm | 100 | 51 |
| CEI-inspired geometry alignment | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 25.29cm | 200 | 51 |
| CEI-inspired geometry alignment | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 25.29cm | 300 | 51 |
| CEI-inspired geometry alignment | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 25.29cm | 500 | 51 |
| CEI-inspired geometry alignment | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 25.29cm | 900 | 51 |
| CEI-inspired geometry alignment | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 25.29cm | 1700 | 51 |
| STRAP-style subtrajectory retrieval | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 53.24cm | 100 | 104 |
| STRAP-style subtrajectory retrieval | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 28.17cm | 200 | 189 |
| STRAP-style subtrajectory retrieval | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 47.29cm | 300 | 271 |
| STRAP-style subtrajectory retrieval | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 54.51cm | 500 | 429 |
| STRAP-style subtrajectory retrieval | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 52.04cm | 900 | 742 |
| STRAP-style subtrajectory retrieval | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 82.70cm | 1700 | 1190 |
| FERT-inspired failure retrieval | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| FERT-inspired failure retrieval | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 50.79cm | 200 | 92 |
| FERT-inspired failure retrieval | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 115.80cm | 300 | 139 |
| FERT-inspired failure retrieval | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 49.43cm | 500 | 270 |
| FERT-inspired failure retrieval | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 66.90cm | 900 | 499 |
| FERT-inspired failure retrieval | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 59.50cm | 1700 | 1029 |
| Failure-guided selection + retargeting | 0 | 0 | 0 | 50 | 0/50 | [0.000,0.071] | 41.07cm | 100 | 45 |
| Failure-guided selection + retargeting | 0 | 1 | 1 | 50 | 0/50 | [0.000,0.071] | 23.26cm | 200 | 76 |
| Failure-guided selection + retargeting | 0 | 2 | 2 | 50 | 0/50 | [0.000,0.071] | 22.81cm | 300 | 76 |
| Failure-guided selection + retargeting | 0 | 4 | 4 | 50 | 0/50 | [0.000,0.071] | 24.62cm | 500 | 112 |
| Failure-guided selection + retargeting | 0 | 8 | 8 | 50 | 0/50 | [0.000,0.071] | 25.31cm | 900 | 173 |
| Failure-guided selection + retargeting | 0 | 16 | 16 | 50 | 0/50 | [0.000,0.071] | 25.35cm | 1700 | 199 |

## What is not established

The hypothesis that failure-guided adaptation beats existing methods is not assumed. A smoke profile has short horizons/tiny evaluation samples and is only an execution check. An incomplete method/budget/seed matrix cannot establish the final research claim. Wilson intervals describe binomial uncertainty within one training seed, not variation across independently trained policies.

CEI-inspired, STRAP-style and FERT-inspired are common-interface adaptations, not official paper reproductions. See the benchmark README for preserved mechanisms and replacements. Source-conditioned synthetic actions do not verify target pushing dynamics. No failed B actions become labels; no hidden B teacher collection is performed.

CUDA-event elapsed timing is a device timeline proxy, not exact GPU-active compute. Peak Torch allocation excludes some EGL/driver allocations. Shared source inspection/embedding preparation, actual cache savings and uncached-equivalent training costs must be read separately.

[CSV](metrics.csv) · [JSON](metrics.json) · [Interaction ledger](rollouts.jsonl) · [Counts](interaction_counts.json)

![Measured learning curves](success_vs_rollouts.png)

## Exported videos

- [b_feasible_lora_seed0_K16_episode_0000.mp4](videos/b_feasible_lora_seed0_K16_episode_0000.mp4)
- [cei_inspired_seed0_K16_episode_0000.mp4](videos/cei_inspired_seed0_K16_episode_0000.mp4)
- [fert_inspired_seed0_K16_episode_0000.mp4](videos/fert_inspired_seed0_K16_episode_0000.mp4)
- [fixed_source_train_seed0_K16_episode_0000.mp4](videos/fixed_source_train_seed0_K16_episode_0000.mp4)
- [our_full_seed0_K16_episode_0000.mp4](videos/our_full_seed0_K16_episode_0000.mp4)
- [pretrained_seed0_K16_episode_0000.mp4](videos/pretrained_seed0_K16_episode_0000.mp4)
- [random_lora_seed0_K16_episode_0000.mp4](videos/random_lora_seed0_K16_episode_0000.mp4)
- [retarget_only_seed0_K16_episode_0000.mp4](videos/retarget_only_seed0_K16_episode_0000.mp4)
- [selection_only_seed0_K16_episode_0000.mp4](videos/selection_only_seed0_K16_episode_0000.mp4)
- [strap_style_seed0_K16_episode_0000.mp4](videos/strap_style_seed0_K16_episode_0000.mp4)
