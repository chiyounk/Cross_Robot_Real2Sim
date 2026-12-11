# Public cross-embodiment benchmarks: reference numbers and our setup (2026-12-04)

## Mirage (RSS 2024, arXiv 2402.19249), robosuite
Table II, image+proprio BC-RNN, source Franka. Each cell is "Franka gripper / default (Robotiq) gripper".
Our runs use the robots' default grippers, so compare with the second number.

| Task | Source | UR5e Oracle | UR5e Mirage-CP (=naive) | UR5e Mirage | Kinova Oracle | Kinova Mirage-CP | Kinova Mirage |
|---|---|---|---|---|---|---|---|
| Lift | 97 | 98/98 | 55/0 | 88/76 | 100/97 | 48/1 | 88/72 |
| Can | 94 | 71/56 | 13/1 | 68/48 | 58/44 | 15/2 | 40/32 |
| Stack | 97 | 97/95 | 17/5 | 84/80 | 99/96 | 12/2 | 76/80 |
| Two Piece | 99 | 97/99 | 16/2 | 96/100 | 89/91 | 32/25 | 84/80 |
| Square | 70 | 73/69 | 22/3 | 68/52 | 48/32 | 8/2 | 40/40 |

The paper does not state the number of trials per cell.

### How our modes map to the paper (official runner `run_robosuite_benchmark.py`, released checkpoints)
- `naive`: the target camera image goes to the source policy. This is the paper's "Mirage - CP".
- `mirage` (official code, no inpainting, no ROS): the source simulator renders the Panda at its own commanded pose, with object state synced from the target. This is the paper's Oracle, not Mirage.
- `simcp`: our ROS-free cross-painting (`mirage_simcp/`, env `XB_SIMCP=1`). The target robot is Telea-inpainted out of the target image (mask dilated 3x3), then the source robot's pixels are pasted from the source render.
  - The official Mirage path needs a ROS rendering node; without it the inpainted image is all zeros.
  - Deviation: the source robot is rendered at its commanded pose. The target tracks that pose to within 0.015 (pos + quat). The paper renders at the target's measured pose.

## Shadow (CoRL 2024, arXiv 2503.00774), no code released
- Mask image:
  - Train: black out the source robot pixels, then overlay the target robot's mask, rendered at the same EEF pose (via OSC), in the same color (black).
  - Test: black out the target robot, then overlay the source robot's mask at the same EEF pose.
  - Objects and background stay RGB.
- Policy and training: CNN Diffusion Policy. 84x84 images, To=2, Ta=8, batch 256, lr 1e-4, 5000 epochs, DDPM 100/100. Absolute EEF pose actions.
- Sim tasks:
  - Stack (951 MimicGen demos), Can (190 robomimic demos), Stack Three, Coffee, Kitchen, Mug Cleanup.
  - Source is Panda + Robotiq 2F-85. Targets: Sawyer, IIWA, UR5e (Robotiq and Franka grippers). 100 rollouts each.
- Reported results: The main results are bar plots only.
  - Text: naive is about 0%; Shadow beats Mirage (re-implemented with DP) on all tasks.
  - Table 1 (Stack): Black-only gives UR5e 0.02, IIWA 0; Shadow gives UR5e 0.97, IIWA 0.97, Panda 0.98.
  - Table 6 (Can, source-on-source upper bound): 0.96.
- Real tasks: Mug, Hexagon, Cups, Blocks.

## MOTIF (arXiv 2602.13764), ManiSkill; code github.com/buduz/MOTIF (no sim data or sim eval code)
- Robots: panda_wristcam, xarm6_robotiq_wristcam, widowxai_wristcam (ManiSkill 3.0.1 has all three).
- Tasks: PushCube, PlaceSphere, PullCube, LiftPegUpright, PickCube, StackCube.
- Protocol (interleaved): Few means first-K demos of 50; Full means 50.
  - Panda: Few on Push and PlaceSphere.
  - xArm6: Few on Pull and LiftPeg.
  - WidowX AI: Few on Pick and Stack.
- Evaluation: 50 rollouts per pair. Transfer is the mean over Few pairs; Global is the mean over all 18 pairs.
- Table 1, Transfer / Global (%):

| Method | 1-shot | 3 | 5 | 10 | 50 |
|---|---|---|---|---|---|
| DP | 15.67/27.00 | 27.00/31.33 | 29.33/30.44 | 38.00/36.11 | 46.00/38.00 |
| HPT | 10.00/21.11 | 15.00/23.44 | 17.33/26.33 | 26.33/29.67 | 44.33/35.11 |
| pi0 | 33.33/45.78 | 38.33/48.22 | 45.67/52.67 | 56.33/59.56 | 67.67/62.89 |
| GR00T N1 | 21.67/43.67 | 33.00/50.67 | 35.00/50.44 | 44.67/50.78 | 57.67/57.44 |
| MOTIF | 36.00/55.78 | 48.33/55.33 | 54.33/60.44 | 60.33/60.44 | 75.00/66.00 |

- Demo generation status (ManiSkill 3.0.1 motion planners):
  - Panda: all 6 tasks.
  - xArm6: only push, pick, and stack. PlaceSphere, PullCube, and LiftPeg would need porting.
  - WidowX AI: no planners.
  - Task envs list only panda/fetch in SUPPORTED_ROBOTS, except PickCube.
