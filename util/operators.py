"""
Created on Fri Dec 11 2026
@author: armin

Tensor operators: pure tensor arithmetic, compatible for jit compiling and torch.compile.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import torch as t
from torch import Tensor


def rankPerImage(batchidx:Tensor, confs:Tensor) -> Tensor:
    """Rank of each detection within its image by descending confidence (0 = highest), in input order."""
    order = confs.sort(descending=True, stable=True)[1]
    order = order[batchidx[order].sort(stable=True)[1]]
    # sorted by image, then by descending confidence: rank = position - start of the image group
    sbidx = batchidx[order]
    rank = t.arange(len(order), device=confs.device) - t.searchsorted(sbidx, sbidx)
    return t.empty_like(order).scatter_(0, order, rank)


def boxIoUBatched(a:Tensor, b:Tensor) -> Tensor:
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


def averagePrecision(tp:Tensor, fp:Tensor, ngt:Tensor, points:int=101) -> Tensor:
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
