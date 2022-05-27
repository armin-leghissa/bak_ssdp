"""
Created on Wed May 25 20:34:24 2022
@author: armin
Decoding modules for the ssd300 architecture, compatible for jit compiling.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from typing import Tuple

import torch as t
from torch import nn
from torch.nn import functional as F


class BBoxScale(nn.Module):
    """
    Scale centroid (cxcywh) boxes, denormalize and convert to ltrb format.
    See: https://towardsdatascience.com/implementing-single-shot-detector-ssd-in-keras-part-v-predictions-decoding-2305a6e4c7a1
    """
    def __init__(self, dboxes, scale_xy=0.1, scale_wh=0.2):
        super().__init__()
        self.scale_xy = scale_xy
        self.scale_wh = scale_wh
        # make it sensitive to .to(device,dtype) calls, but not for state_dict and training
        self.register_buffer('dboxes', dboxes.unsqueeze(0), persistent=False)

    def forward(self, x:Tuple[t.Tensor, t.Tensor]):
        # input are 2 tensors from ssd300: locations, confidences: Nx4x8732, Nx81x8732
        boxes, scores = x
        boxes = boxes.permute(0, 2, 1)
        scores = scores.permute(0, 2, 1)

        # rescale boxes
        boxes[:, :, :2] = boxes[:, :, :2]*self.scale_xy
        boxes[:, :, 2:] = boxes[:, :, 2:]*self.scale_wh

        # denormalize boxes encoded with standard deviation
        boxes[:, :, :2] = boxes[:, :, :2]*self.dboxes[:, :, 2:] + self.dboxes[:, :, :2]
        boxes[:, :, 2:] = boxes[:, :, 2:].exp()*self.dboxes[:, :, 2:]

        # transform to ltrb
        boxes[:, :, 0] = boxes[:, :, 0] - 0.5*boxes[:, :, 2] # l
        boxes[:, :, 1] = boxes[:, :, 1] - 0.5*boxes[:, :, 3] # t
        boxes[:, :, 2] = boxes[:, :, 0] + 0.5*boxes[:, :, 2] # r
        boxes[:, :, 3] = boxes[:, :, 1] + 0.5*boxes[:, :, 3] # b

        # scores will now be probabilities
        return boxes, F.softmax(scores, dim=-1)
