"""
Created on Sun May 22 17:15:01 2022
@author: armin

Loss functions for SSDP.
For additional info, see: http://jany.st/post/2017-11-05-single-shot-detector-ssd-from-scratch-in-tensorflow.html
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import torch
from torch import nn


class SSDLoss(nn.Module):
    """
    Original SSD300v1.1 loss function by NVIDIA.
    Changes made: variances encoding moved to the encoding module.

    Implements the loss as the sum of the followings:
    1. Confidence Loss: All labels, with hard negative mining
    2. Localization Loss: Only on positive labels
    """
    def __init__(self, ratio:int=3):
        """
        Parameters
        ----------
        ratio : int, optional
            Negative-to-positive ratio for hard negative mining. The default is 3.
        """
        super().__init__()
        self.loc_loss = nn.SmoothL1Loss(reduction='none')

        # TODO: initialize providing weights from unbalanced classes.
        self.con_loss = nn.CrossEntropyLoss(reduction='none')
        self.ratio = ratio


    def forward(self, ploc:torch.Tensor, plabel:torch.Tensor, gloc:torch.Tensor, glabel:torch.Tensor) -> torch.Tensor:
        """
        ploc, plabel: Bx4xP, BxLxP
            predicted location and labels

        gloc, glabel: Bx4xP, BxP
            ground truth location and labels
        """
        mask = glabel > 0
        pos_num = mask.sum(dim=1)

        # sum on four coordinates, and mask
        sl1 = self.loc_loss(ploc, gloc).sum(dim=1)
        sl1 = (mask.float()*sl1).sum(dim=1)

        # hard negative mining
        con = self.con_loss(plabel, glabel.long())

        # positive mask will never selected
        con_neg = con.clone()
        con_neg[mask] = 0
        _, con_idx = con_neg.sort(dim=1, descending=True)
        _, con_rank = con_idx.sort(dim=1)

        # number of negative three times positive
        neg_num = torch.clamp(self.ratio*pos_num, max=mask.size(1)).unsqueeze(-1)
        neg_mask = con_rank < neg_num
        closs = (con*(mask.float() + neg_mask.float())).sum(dim=1)

        # avoid no object detected
        total_loss = sl1 + closs
        num_mask = (pos_num > 0).float()
        pos_num = pos_num.float().clamp(min=1e-6)
        ret = (total_loss*num_mask/pos_num).mean(dim=0)
        return ret
