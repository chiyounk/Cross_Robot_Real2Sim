# Changes made to the Mirage robosuite runner for the baseline rows

The Mirage repository has no license file, so its files are not redistributed here. The baseline rows were produced by the official runner `mirage/benchmark/robosuite/run_robosuite_benchmark.py` and its two companion scripts, with the small insertions listed below. Each insertion is inactive unless its environment variable is set. The code we wrote is in this folder.

| Insertion | File in `mirage/benchmark/robosuite/` | Active when | What it does |
| --- | --- | --- | --- |
| SmolVLA source policy | `evaluate_policy_demo_source_robot_server.py`, where the server loads the robomimic policy for the Panda | `XB_VLA_ROOT` is set | `self.policy = SmolVLARollout(self.task)` from [`xb_vla_policy.py`](xb_vla_policy.py) replaces the released robomimic policy. It takes the same RolloutPolicy-style calls and returns the 7-D OSC delta action |
| Late server start | `evaluate_policy_demo_target_robot_client.py`, socket connect | always (retry loop) | Retries the connection for up to 600 s, because the SmolVLA server binds only after the model is loaded |
| Target mask hand-over | `evaluate_policy_demo_target_robot_client.py`, naive mode | `XB_SIMCP=1` | Saves the target robot's `agentview_segmentation_robot_only` mask, vertically flipped, as `naive_mask.npy` |
| Cross-painting | `evaluate_policy_demo_source_robot_server.py`, before the policy query in naive mode | `XB_SIMCP=1` | Replaces the naive target image with `xb_cross_paint(...)` from [`xb_cross_paint.py`](xb_cross_paint.py), and writes a debug strip for the first demo |

The other changes to the bundled robosuite/robomimic forks (a torch 2.6 load fix, a crash guard for single-frame policies and a configurable camera size) are listed in [PATCHES_mirage.txt](PATCHES_mirage.txt).

Mode names used in the result tables:

| Name | Runner setting | Meaning |
| --- | --- | --- |
| `naive` | `naive: true` | The source policy sees the raw target-robot image; the target tracks the source end-effector pose |
| `simcp` | `naive: true` + `XB_SIMCP=1` | Our ROS-free cross-painting. The SmolVLA rows use `XB_SIMCP_DILATE=0`. The BC-RNN `simcp` rows use one 3×3 dilation, and `simcpnodil` uses none |
| `oracle` (`mirage` for BC-RNN) | official `mirage` mode without a ROS renderer | The policy sees the source simulator's own render of the Panda at its commanded pose, with object state synced from the target. This is the paper's Oracle, an upper bound on cross-painting |
