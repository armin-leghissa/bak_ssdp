"""
Created on Sat Jun 18 15:55:03 2022
@author: armin

Modules for encoding the ground-truth data
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from data.pdestre import L, A

from typing import Tuple
import torch as t
import torch.nn.functional as F
from torch import nn, Tensor
from torchvision import ops as O


class OneHotEncoding(nn.Module):
    def __init__(self, attributes=(A.gender, A.body, A.ethnicity)):
        super().__init__()
        sizes = t.tensor((len(L.attributes()[a]) for a in attributes), dtype=t.uint8)
        nclasses = attributes.prod()
        # make it sensitive to .to(device,dtype) calls, but not for state_dict and training
        self.register_buffer('nclasses', nclasses, persistent=False)

    def forward(self, x):
        return x


class SSDEncoding0(nn.Module):
    """
    Module description.
    """
    def __init__(self, priors, threshold=0.49):
        """
        Parameters
        ----------
        priors : FloatTensor, Px4, ltrb, relative
            The precalculated prior boxes.
        threshold : float, optional
            Overlap threshold for matching boxes. The default is 0.49 (instead of originally 0.5 due float precision).
        """
        super().__init__()
        self.register_buffer('priors', priors, persistent=False)
        self.threshold = threshold

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        """
        Parameters
        ----------
        x : Tuple[Tensor, Tensor, Tensor]
            3 tensors: images, boxes, classes.
            images: BxCxHxW, boxes: BxMx4, ltrb, relative, classes: BxM

        Returns
        -------
        frame : FloatTensor
            image, unchanged.
        boxes : FloatTensor
            BxPx4, ltrb, relative.
        classes : LongTensor
            BxP.
        """
        frame, boxes, classes = x
        # Batchsize, Maxsize (from padding) and Priors (count for one image)
        B, M = boxes.shape[:2]
        P = self.priors.shape[0]
        dev = self.priors.device

        # box_iou takes BMx4 tensors, returns BMxP tensors
        boxes = boxes.view(-1, 4)
        classes = classes.flatten()
        overlaps = O.box_iou(boxes, self.priors)

        # find max overlaps which has to happen separated by dimensions
        overlaps = overlaps.view(B,M,-1)
        maxPriorOverlap, maxPriorIdx = overlaps.max(2) # BxM
        maxTruthOverlap, maxTruthIdx = overlaps.max(1) # BxP

        # align indices to B*P addressing and flatten (index_xxx() only support 1D indices)
        sp = t.linspace(0, P*(B-1), B, dtype=t.int64, device=dev)
        st = t.linspace(0, M*(B-1), B, dtype=t.int64, device=dev)
        maxPriorIdx.permute(1,0).add_(sp)
        maxTruthIdx.permute(1,0).add_(st)
        maxPriorOverlap = maxPriorOverlap.flatten()
        maxTruthOverlap = maxTruthOverlap.flatten()
        maxPriorIdx = maxPriorIdx.flatten()
        maxTruthIdx = maxTruthIdx.flatten()

        # filter IoU > 0.5, find indices
        mask = (maxPriorOverlap > self.threshold) # BM
        idx = t.arange(0, B*M, dtype=t.int64, device=dev)[mask]
        maxPriorIdx = maxPriorIdx[idx]
        maxTruthIdx = maxTruthIdx[maxPriorIdx]

        # copy ground truth to ouput priors
        lout = t.zeros(P*B, dtype=t.uint8, device=dev)
        bout = self.priors.repeat(B, 1)
        lout[maxPriorIdx] = classes[maxTruthIdx]
        bout[maxPriorIdx, :] = boxes[maxTruthIdx, :]

        return frame, bout.view(B, P, 4), lout.view(B, P)


class SSDEncoding1(nn.Module):
    """
    Module description.
    """
    def __init__(self, priors, threshold=0.49):
        """
        Parameters
        ----------
        priors : FloatTensor, Px4, ltrb, relative
            The precalculated prior boxes.
        threshold : float, optional
            Overlap threshold for matching boxes. The default is 0.49 (instead of originally 0.5 due float precision).
        """
        super().__init__()
        self.register_buffer('priors', priors, persistent=False)
        self.threshold = threshold

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        """
        Parameters
        ----------
        x : Tuple[Tensor, Tensor, Tensor]
            3 tensors: images, boxes, classes.
            images: BxCxHxW, boxes: BxMx4, ltrb, relative, classes: BxM

        Returns
        -------
        frame : FloatTensor
            image, unchanged.
        boxes : FloatTensor
            BxPx4, ltrb, relative.
        classes : LongTensor
            BxP.
        """
        frame, boxes, classes = x
        # Batchsize, Maxsize (from padding) and Priors (count for one image)
        B, M = boxes.shape[:2]
        P = self.priors.shape[0]
        dev = self.priors.device

        # box_iou takes BMx4 tensors, returns BMxP tensors
        boxes = boxes.view(-1, 4)
        classes = classes.flatten()
        overlaps = O.box_iou(boxes, self.priors)

        # find max overlaps which has to happen separated by dimensions
        overlaps = overlaps.view(B,M,-1)
        maxPriorOverlap, iP = overlaps.max(2) # BxM
        maxTruthOverlap, _ = overlaps.max(1) # BxP
        maxPriorOverlap = maxPriorOverlap.flatten()
        maxTruthOverlap = maxTruthOverlap.flatten()
        # shift indices batch-wise by P
        shift = t.linspace(0, P*(B-1), B, dtype=t.int64, device=dev)
        iP.permute(1,0).add_(shift)
        iP = iP.flatten()

        # filter IoU > 0.5 and set data from ground truth
        mask = (maxPriorOverlap > self.threshold) # BM
        iP = iP[mask]
        lout = t.zeros(P*B, dtype=t.uint8, device=dev)
        bout = self.priors.repeat(B, 1)
        lout[iP] = classes[mask]
        bout[iP,:] = boxes[mask,:]

        return frame, bout.view(B, P, 4), lout.view(B, P)
