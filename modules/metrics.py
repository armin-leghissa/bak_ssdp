"""
Created on Wed Dec  9 2026
@author: armin

Evaluation metrics for the ssd300 architecture, compatible for jit compiling.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from typing import Tuple

import torch as t
from torch import nn, Tensor


def boxIoUBatched(a:Tensor, b:Tensor):
    """
    Pairwise IoU of two batches of ltrb boxes.

    Parameters
    ----------
    a : Tensor
        Boxes, BxNx4.
    b : Tensor
        Boxes, BxMx4.

    Returns
    -------
    Tensor
        IoU, BxNxM.
    """
    lt = t.maximum(a[:, :, None, :2], b[:, None, :, :2])
    rb = t.minimum(a[:, :, None, 2:], b[:, None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area_a = (a[:, :, 2:] - a[:, :, :2]).prod(-1)
    area_b = (b[:, :, 2:] - b[:, :, :2]).prod(-1)
    union = area_a[:, :, None] + area_b[:, None, :] - inter
    return inter / union.clamp(min=1e-12)


def averagePrecision(tp:Tensor, fp:Tensor, ngt:Tensor, points:int=101):
    """
    Average precision from true and false positive flags in descending score order.

    The PR curve is accumulated along the last dimension. Entries where both flags are 0 (other classes,
    empty slots) only repeat the previous PR point. The precision is replaced by its monotone envelope
    (maximum precision at equal or higher recall).

    Parameters
    ----------
    tp : Tensor
        True positive flags, ...xN.
    fp : Tensor
        False positive flags, ...xN.
    ngt : Tensor
        Number of ground truth boxes, ... .
    points : int, optional
        Number of equidistant recall points for the interpolation (101: COCO),
        0 for the area under the complete envelope (all points, PASCAL VOC since 2010). The default is 101.

    Returns
    -------
    Tensor
        Average precision, ... (0 where there is no ground truth).
    """
    # work on 2d tensors: LxN
    L, N = ngt.numel(), tp.shape[-1]
    ctp = tp.reshape(L, N).double().cumsum(-1)
    cfp = fp.reshape(L, N).double().cumsum(-1)
    n = ngt.reshape(-1, 1).double()
    recall = ctp / n.clamp(min=1)
    precision = ctp / (ctp + cfp).clamp(min=1)
    precision = precision.flip(-1).cummax(-1).values.flip(-1)

    if points > 0:
        # precision at the first point reaching each recall threshold (0 if never reached)
        # thresholds i*(1/(points-1)) as np.linspace (pycocotools): bitwise equal, recall often hits them exactly
        rt = t.arange(points, dtype=recall.dtype, device=recall.device) * (1.0 / (points - 1))
        rt = rt.expand(recall.shape[0], points).contiguous()
        # sentinel point (recall 2, precision 0) for thresholds never reached, keeps the sequence non-empty
        col = t.zeros((L, 1), dtype=recall.dtype, device=recall.device)
        r = t.cat([recall, col + 2.], -1)
        p = t.cat([precision, col], -1)
        ap = p.gather(-1, t.searchsorted(r, rt)).mean(-1)
    else:
        dr = t.diff(recall, dim=-1, prepend=t.zeros((L, 1), dtype=recall.dtype, device=recall.device))
        ap = (dr * precision).sum(-1)
    return (ap * (n.squeeze(1) > 0)).view(ngt.shape)


class DetectionMetrics(nn.Module):
    """
    Detection metrics over an evaluation run: mAP over the attribute classes, person AP and
    balanced attribute accuracy.

    The predictions are decoded and filtered (NMS) as in deployment, then matched greedily to the
    ground truth: per image in descending score order, each detection takes the unmatched ground truth
    box of highest IoU (>= iou_treshold), as in COCO. The matching is done twice:
        - class-aware (same label only) for the mAP over the attribute classes,
        - class-agnostic (any label) for the person AP and the confusion of attribute labels.
    The results are stored per detection slot (confidence, label, match flags) in fixed size buffers on the
    device for up to capacity images, so the AP is exact (no score binning). The only synchronization is one
    per batch for the length of the matching loop (the maximum number of detections of an image).
    Usage: reset(), forward() per batch, compute().
    NOTE: the decoding works in-place on the box predictions, so call it after the loss.
    """
    def __init__(self, decode:nn.Module, filter:nn.Module, classes:int, capacity:int, iou_treshold=0.5,
                 minprob=0.15, points=101):
        """
        Parameters
        ----------
        decode : nn.Module
            Box decoding, e.g. decoding.BBoxDecode.
        filter : nn.Module
            NMS filter with batch indices, e.g. decoding.FilterNMS2 (topk per image bounds the detections).
        classes : int
            Number of classes, background excluded.
        capacity : int
            Maximum number of images of one evaluation run (e.g. the size of the test set).
        iou_treshold : float, optional
            Minimum IoU of a match. The default is 0.5.
        minprob : float, optional
            Minimum confidence of a matched detection counted for the attribute confusion. The default is 0.15.
        points : int, optional
            Recall points for the AP interpolation, see averagePrecision(). The default is 101.
        """
        super().__init__()
        self.decode = decode
        self.filter = filter
        self.classes = classes
        self.iou_treshold = iou_treshold
        self.minprob = minprob
        self.points = points
        # NOTE: topk of the filter bounds the detections per image, it fixes the number of slots per image.
        self.maxdet = int(filter.topk)

        # detection slots: maxdet per image; count: used slots (host side, known without synchronization)
        N = capacity * self.maxdet
        self.count = 0
        self.register_buffer('confs', t.zeros(N), persistent=False)
        self.register_buffer('labels', t.zeros(N, dtype=t.int64), persistent=False)
        self.register_buffer('valid', t.zeros(N, dtype=t.bool), persistent=False)
        self.register_buffer('hit_c', t.zeros(N, dtype=t.bool), persistent=False)
        self.register_buffer('hit_p', t.zeros(N, dtype=t.bool), persistent=False)
        self.register_buffer('ngt', t.zeros(classes, dtype=t.int64), persistent=False)
        self.register_buffer('confusion', t.zeros(classes*classes, dtype=t.int64), persistent=False)

    @t.jit.export
    def reset(self):
        """Clear all accumulated values."""
        self.count = 0
        self.ngt.zero_()
        self.confusion.zero_()

    def _pad(self, boxes:Tensor, labels:Tensor, confs:Tensor, bidx:Tensor, B:int):
        """Scatter the flat detections (sorted by descending confidence) into BxD tensors, ranked per image."""
        D = self.maxdet
        # stable sort by image keeps the descending confidence order within each image
        bidx, order = bidx.sort(stable=True)
        boxes, labels, confs = boxes[order], labels[order], confs[order]
        counts = t.bincount(bidx, minlength=B)
        starts = counts.cumsum(0) - counts
        rank = t.arange(len(bidx), device=bidx.device) - starts[bidx]
        # rank < D holds by the per image topk of the filter, clamp only guards the indexing
        pos = bidx * D + rank.clamp(max=D-1)

        pboxes = t.zeros((B*D, 4), dtype=boxes.dtype, device=boxes.device).index_copy_(0, pos, boxes)
        plabels = t.zeros(B*D, dtype=t.int64, device=boxes.device).index_copy_(0, pos, labels.long())
        pconfs = t.zeros(B*D, dtype=confs.dtype, device=boxes.device).index_copy_(0, pos, confs)
        pvalid = t.zeros(B*D, dtype=t.bool, device=boxes.device).index_fill_(0, pos, True)
        return pboxes.view(B, D, 4), plabels.view(B, D), pconfs.view(B, D), pvalid.view(B, D)

    def forward(self, preds:Tuple[Tensor, Tensor], targets:Tuple[Tensor, Tensor]):
        """
        Match the detections of one batch and accumulate the results.
        Following sizes are used:
            B = batchsize
            C = classes count
            P = priors count
            M = maximum ground truth boxes (padding)

        Parameters
        ----------
        preds : Tuple[Tensor, Tensor]
            Network output: boxes (Bx4xP) and scores (Bx(C+1)xP).
        targets : Tuple[Tensor, Tensor]
            Ground truth: boxes (normalized, ltrb, BxMx4) and labels (BxM, 0: padding).
        """
        gboxes, glabels = targets
        B = gboxes.shape[0]
        C, D = self.classes, self.maxdet
        n = B * D
        if self.count + n > self.valid.shape[0]:
            raise RuntimeError("DetectionMetrics: capacity exceeded, call reset() before each evaluation run.")

        boxes, labels, confs, bidx = self.filter(self.decode(preds))
        dboxes, dlabels, dconfs, dvalid = self._pad(boxes, labels, confs, bidx.long(), B)

        # ground truth labels are 1-based (0: padding/background), detection labels 0-based
        glabels = glabels.long() - 1
        gvalid = glabels >= 0

        # eligible pairs (BxDxM): valid ground truth, sufficient overlap; class-aware also same label
        iou = boxIoUBatched(dboxes, gboxes.to(dboxes.dtype))
        agnostic = dvalid.unsqueeze(2) & gvalid.unsqueeze(1) & (iou >= self.iou_treshold)
        aware = agnostic & (dlabels.unsqueeze(2) == glabels.unsqueeze(1))

        # greedy matching in descending score order, vectorized over the batch.
        # the loop runs over the ranks up to the maximum number of detections of an image (one synchronization,
        # mostly far below topk). NOTE: sequential by definition, exclude it from torch.compile.
        taken_c = t.zeros_like(gvalid)
        taken_p = t.zeros_like(gvalid)
        hit_c = t.zeros_like(dvalid)
        hit_p = t.zeros_like(dvalid)
        match_p = t.zeros_like(dlabels)
        for r in range(int(dvalid.sum(1).max())):
            ious = iou[:, r]
            best, j = t.where(aware[:, r] & ~taken_c, ious, -1.).max(1)
            hit = best >= 0
            taken_c.scatter_(1, j.unsqueeze(1), (taken_c.gather(1, j.unsqueeze(1)) | hit.unsqueeze(1)))
            hit_c[:, r] = hit
            best, j = t.where(agnostic[:, r] & ~taken_p, ious, -1.).max(1)
            hit = best >= 0
            taken_p.scatter_(1, j.unsqueeze(1), (taken_p.gather(1, j.unsqueeze(1)) | hit.unsqueeze(1)))
            hit_p[:, r] = hit
            match_p[:, r] = glabels.gather(1, j.unsqueeze(1)).squeeze(1)

        # store the detection slots (empty ones are invalid), count the ground truth
        a, e = self.count, self.count + n
        self.confs[a:e] = dconfs.view(-1)
        self.labels[a:e] = dlabels.view(-1)
        self.valid[a:e] = dvalid.view(-1)
        self.hit_c[a:e] = hit_c.view(-1)
        self.hit_p[a:e] = hit_p.view(-1)
        self.count = e
        self.ngt.scatter_add_(0, glabels.clamp(min=0).view(-1), gvalid.view(-1).long())

        # attribute confusion (true x predicted) of the class-agnostic matches above minprob
        counted = (dvalid & hit_p & (dconfs >= self.minprob)).view(-1)
        cc = match_p.view(-1).clamp(min=0) * C + dlabels.view(-1)
        self.confusion.scatter_add_(0, cc, counted.long())

    @t.jit.export
    def compute(self):
        """
        Compute the metrics from the accumulated values (on the device, no synchronization).

        Returns
        -------
        metrics : Tensor
            mAP over the classes with ground truth, person AP, balanced attribute accuracy; 3.
        ap : Tensor
            AP per class, C.
        confusion : Tensor
            Attribute confusion of matched detections, true x predicted, CxC.
        """
        C = self.classes
        # all detections of the run in descending confidence order (empty slots last, both flags 0)
        valid = self.valid[:self.count]
        order = t.where(valid, self.confs[:self.count], -1.).argsort(descending=True, stable=True)
        valid, labels = valid[order], self.labels[:self.count][order]
        hit_c, hit_p = self.hit_c[:self.count][order], self.hit_p[:self.count][order]

        # class AP: flags per class, CxN
        member = valid & (labels == t.arange(C, device=labels.device).unsqueeze(1))
        ap = averagePrecision(member & hit_c, member & ~hit_c, self.ngt, self.points)
        has = (self.ngt > 0).double()
        mAP = (ap * has).sum() / has.sum().clamp(min=1)
        pap = averagePrecision(valid & hit_p, valid & ~hit_p, self.ngt.sum(), self.points)

        confusion = self.confusion.view(C, C)
        rows = confusion.sum(1)
        recall = confusion.diagonal().double() / rows.clamp(min=1)
        present = (rows > 0).double()
        bacc = (recall * present).sum() / present.sum().clamp(min=1)
        return t.stack([mAP, pap, bacc]).float(), ap.float(), confusion
