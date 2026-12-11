"""ROS-free cross-painting used for the Mirage baseline rows (our code, not part of the Mirage release).

The official Mirage robosuite runner renders the source robot through a ROS 2 / Gazebo node. Without that node the
cross-painted image is empty. In simulation both robots are available, so this function builds the cross-painted
target image directly:

  1. remove the target robot from the target camera image with fast-marching (Telea) inpainting, using the target
     robot's segmentation mask (optionally dilated);
  2. paste the source (Panda) robot's pixels from the source simulator's render of the same camera.

It was inserted into Mirage's `mirage/benchmark/robosuite/` scripts at three points, each guarded by the environment
variable `XB_SIMCP=1` so the default behaviour is unchanged:

  * `evaluate_policy_demo_target_robot_client.py`: in naive mode, also save the target robot mask
    (`agentview_segmentation_robot_only`, vertically flipped) next to `naive_input.npy` as `naive_mask.npy`;
  * `evaluate_policy_demo_source_robot_server.py`: before the policy query in naive mode, replace the naive target image
    with `xb_cross_paint(target_img, naive_mask, obs['agentview_image'], source_mask)`;
  * the same file: a debug strip of (naive, inpainted, cross-painted, source) images for the first demo.

`XB_SIMCP_DILATE` sets the number of 3x3 dilation iterations of the target mask (default 1). The SmolVLA rows use 0:
on Can-UR5e with the released BC-RNN policy, one dilation gave 10/50 and none gave 20/50 (Oracle 22/50).

Deviation from the paper: the source robot is rendered at its commanded pose, which the target tracks within 0.015
(position + quaternion). The paper renders it at the target's measured pose.
"""
import os

import cv2
import numpy as np


def xb_cross_paint(tgt_chw, tgt_mask, src_chw, src_mask):
    tgt = (np.clip(tgt_chw.transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8)
    tm = (np.squeeze(tgt_mask) > 0).astype(np.uint8)
    iterations = int(os.environ.get('XB_SIMCP_DILATE', '1'))
    if iterations > 0:
        tm = cv2.dilate(tm, np.ones((3, 3), np.uint8), iterations=iterations)
    inp = cv2.inpaint(tgt, tm, 3, cv2.INPAINT_TELEA).astype(np.float32) / 255.0
    sm = np.squeeze(src_mask) > 0
    out = np.where(sm[..., None], src_chw.transpose(1, 2, 0), inp)
    return out.transpose(2, 0, 1).astype(tgt_chw.dtype), inp
