"""
Created on Sat Jun 18 15:55:03 2022
@author: armin

Modules for encoding the ground-truth data
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import torch as t
from torch import nn
from torchvision import ops as O


class SSDEncoding0(nn.Module):
    """
    Batch capable SSD encoding, inspired by original implementation, NVIDIA's SSD300v1.1.
    See also: https://github.com/amdegroot/ssd.pytorch/blob/master/layers/box_utils.py
    """
    def __init__(self, priors, threshold=0.5, variances=(0.1, 0.2)):
        """
        Parameters
        ----------
        priors : FloatTensor, Px4, ltrb, relative
            The precalculated prior boxes.
        threshold : float, optional
            Overlap threshold for matching boxes. The default is 0.5.
        variances : Tuple[float, float]
            Box variances for encoding. The default is (0.1, 0.2).
        """
        super().__init__()
        self.register_buffer('priors', priors, persistent=False)
        self.threshold = threshold
        self.v0, self.v1 = variances

    def forward(self, boxes:t.Tensor, labels:t.Tensor):
        """
        Parameters
        ----------
        boxes : FloatTensor
            bounding boxes: BxMx4, ltrb, relative.
        labels : ByteTensor
            class indices: BxM.

        Returns
        -------
        boxes : FloatTensor
            Bx4xP, ccwh, encoded.
        labels : ByteTensor
            BxP.
        """
        # Batchsize, Maxsize (from padding) and Priors (count for one image)
        B, M = boxes.shape[:2]
        P = self.priors.shape[0]
        dev = self.priors.device

        # box_iou takes BMx4 tensors, returns BMxP tensors
        boxes = boxes.view(-1, 4)
        labels = labels.flatten()
        overlaps = O.box_iou(boxes, self.priors)

        # find max overlaps which has to happen separated by dimensions
        overlaps = overlaps.view(B,M,-1)
        iP = overlaps.argmax(2) # BxM
        maxTruthOverlap, iT = overlaps.max(1) # BxP

        # align indices to BM and BP addressing and flatten
        sp = t.linspace(0, P*(B-1), B, dtype=t.int64, device=dev)
        st = t.linspace(0, M*(B-1), B, dtype=t.int64, device=dev)
        iP.permute(1,0).add_(sp)
        iT.permute(1,0).add_(st)
        maxTruthOverlap = maxTruthOverlap.flatten()
        iP = iP.flatten() # BM
        iT = iT.flatten() # BP

        # ensure every gt matches with its prior of max overlap. padded gt (label 0) is redirected to a dummy slot
        # (index BP) instead of being removed: fixed shapes, no data dependent sizes (torch.compile).
        valid = (labels > 0)
        iP = t.where(valid, iP, B*P)
        idx = t.arange(0, B*M, dtype=t.int64, device=dev)
        maxTruthOverlap = t.cat((maxTruthOverlap, maxTruthOverlap.new_zeros(1)))
        iT = t.cat((iT, iT.new_zeros(1)))
        maxTruthOverlap[iP] = 2.0
        iT[iP] = idx
        maxTruthOverlap, iT = maxTruthOverlap[:-1], iT[:-1]

        # priors, ccwh elements for the final encoding step
        priors = self.priors.repeat(B, 1)
        pcc = (priors[:, :2] + priors[:, 2:]) / 2
        pwh = priors[:, 2:] - priors[:, :2]

        # IoU > threshold: ground truth, otherwise background (prior box, label 0)
        mask = (maxTruthOverlap > self.threshold)
        lout = t.where(mask, labels[iT], 0).to(t.uint8)
        bout = t.where(mask.unsqueeze(1), boxes[iT], priors)

        # convert boxes to ccwh format
        cc = (bout[:, :2] + bout[:, 2:]) / 2
        wh = bout[:, 2:] - bout[:, :2]

        # encode boxes utilizing variances
        cc = (cc - pcc) / (self.v0 * pwh)
        wh = t.log(wh/pwh) / self.v1
        bout[:, :2], bout[:, 2:] = cc, wh

        # loss expects formats: Bx4xP, BxP.
        # NOTE: bout holds one row per prior (BPx4), so it must be transposed, view(B, 4, P) would mix up priors and coordinates.
        return bout.view(B, P, 4).transpose(1, 2).contiguous(), lout.view(B, P)


class SSDEncoding1(nn.Module):
    """
    Batch capable SSD encoding, alternative, simplified implementation.
    NOTE: this algorithm is experimental and produces different results.
    See also: https://github.com/amdegroot/ssd.pytorch/blob/master/layers/box_utils.py
    """
    def __init__(self, priors, threshold=0.5, variances=(0.1, 0.2)):
        """
        Parameters
        ----------
        priors : FloatTensor, Px4, ltrb, relative
            The precalculated prior boxes.
        threshold : float, optional
            Overlap threshold for matching boxes. The default is 0.5.
        variances : Tuple[float, float]
            Box variances for encoding. The default is (0.1, 0.2).
        """
        super().__init__()
        self.register_buffer('priors', priors, persistent=False)
        self.threshold = threshold
        self.v0, self.v1 = variances

    def forward(self, boxes, labels):
        """
        Parameters
        ----------
        boxes : FloatTensor
            bounding boxes: BxMx4, ltrb, relative.
        labels : ByteTensor
            class indices: BxM.

        Returns
        -------
        boxes : FloatTensor
            Bx4xP, ccwh, encoded.
        labels : ByteTensor
            BxP.
        """
        # Batchsize, Maxsize (from padding) and Priors (count for one image)
        B, M = boxes.shape[:2]
        P = self.priors.shape[0]
        dev = self.priors.device

        # box_iou takes BMx4 tensors, returns BMxP tensors
        boxes = boxes.view(-1, 4)
        labels = labels.flatten()
        overlaps = O.box_iou(boxes, self.priors)

        # find max overlaps which has to happen separated by dimensions
        overlaps = overlaps.view(B,M,-1)
        maxPriorOverlap, iP = overlaps.max(2) # BxM
        maxPriorOverlap = maxPriorOverlap.flatten()
        # shift indices batch-wise by P
        shift = t.linspace(0, P*(B-1), B, dtype=t.int64, device=dev)
        iP.permute(1,0).add_(shift)
        iP = iP.flatten()

        # construct output tensors
        lout = t.zeros(P*B, dtype=t.uint8, device=dev)
        bout = self.priors.repeat(B, 1)
        # ccwh elements of priors for final encoding step
        pcc = (bout[:, :2] + bout[:, 2:]) / 2
        pwh = bout[:, 2:] - bout[:, :2]

        # filter IoU > threshold and set data from ground truth
        mask = (maxPriorOverlap > self.threshold) # BM
        iP = iP[mask]
        lout[iP] = labels[mask]
        bout[iP,:] = boxes[mask,:]

        #convert boxes to ccwh format
        cc = (bout[:,:2] + bout[:,2:])/2
        wh = bout[:,2:] - bout[:,:2]

        # encode boxes utilizing variances
        cc = (cc - pcc) / (self.v0 * pwh)
        wh = t.log(wh/pwh) / self.v1
        bout[:, :2], bout[:, 2:] = cc, wh

        # loss expects formats: Bx4xP, BxP.
        # NOTE: bout holds one row per prior (BPx4), so it must be transposed, view(B, 4, P) would mix up priors and coordinates.
        return bout.view(B, P, 4).transpose(1, 2).contiguous(), lout.view(B, P)
