"""
Created on Wed May 25 23:04:52 2022
@author: armin
Utilities for generating default boxes.
The algorithms are the original ones, except turned to utility functions.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from typing import Sequence

import torch
import itertools
import numpy as np
from math import sqrt


def xywh(fig_size:int, feat_size:Sequence[int], steps:Sequence[int], scales:Sequence[int],
         aspect_ratios:Sequence[Sequence[int]], clamp:bool=True) -> torch.Tensor:
    """
    Calculate default boxes in xywh format, acoording given config.
    According to https://github.com/weiliu89/caffe
    Calculation method slightly different from paper
    """
    fk = fig_size/np.array(steps)
    default_boxes = []

    # size of feature and number of feature
    for idx, sfeat in enumerate(feat_size):
        sk1 = scales[idx]/fig_size
        sk2 = scales[idx+1]/fig_size
        sk3 = sqrt(sk1*sk2)
        all_sizes = [(sk1, sk1), (sk3, sk3)]

        for alpha in aspect_ratios[idx]:
            w, h = sk1*sqrt(alpha), sk1/sqrt(alpha)
            all_sizes.append((w, h))
            all_sizes.append((h, w))
        for w, h in all_sizes:
            for i, j in itertools.product(range(sfeat), repeat=2):
                cx, cy = (j+0.5)/fk[idx], (i+0.5)/fk[idx]
                default_boxes.append((cx, cy, w, h))

    dboxes = torch.tensor(default_boxes, dtype=torch.float)
    if clamp: dboxes.clamp_(min=0, max=1)
    return dboxes


def ltrb(fig_size:int, feat_size:Sequence[int], steps:Sequence[int], scales:Sequence[int],
         aspect_ratios:Sequence[Sequence[int]]) -> torch.Tensor:
    """
    Default boxes in ltrb format, for IoU calculation and encoding.

    As in NVIDIA's original, they are derived from the clamped xywh boxes and are not clamped again,
    so their centers and sizes are exactly the default boxes used for decoding (see xywh()).
    NOTE: clamping in ltrb format would shift centers and sizes of large and border boxes,
    so encoding and decoding would refer to different default boxes.

    Parameters
    ----------
    fig_size : int
        Input image size in px.
    feat_size : list of int
        Sizes of the feature maps.
    steps : list of int
        Strides of the feature maps in px.
    scales : list of int
        Box scales in px, one more than feature maps.
    aspect_ratios : list of list of int
        Additional aspect ratios per feature map.

    Returns
    -------
    torch.Tensor
        Default boxes, Px4, ltrb, relative (may exceed [0, 1] for large boxes).
    """
    dboxes = xywh(fig_size, feat_size, steps, scales, aspect_ratios, clamp=True)
    dboxes_ltrb = dboxes.clone()
    dboxes_ltrb[:, 0] = dboxes[:, 0] - 0.5 * dboxes[:, 2]
    dboxes_ltrb[:, 1] = dboxes[:, 1] - 0.5 * dboxes[:, 3]
    dboxes_ltrb[:, 2] = dboxes[:, 0] + 0.5 * dboxes[:, 2]
    dboxes_ltrb[:, 3] = dboxes[:, 1] + 0.5 * dboxes[:, 3]
    return dboxes_ltrb
