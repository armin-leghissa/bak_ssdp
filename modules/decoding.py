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
import torchvision.ops as O

from util.operators import rankPerImage


class BBoxDecode(nn.Module):
    """
    Scale centroid (cxcywh) boxes, denormalize and convert to ltrb format.
    Decode locations from predictions using priors to undo the encoding
    we did for offset regression at train time
    See: https://towardsdatascience.com/implementing-single-shot-detector-ssd-in-keras-part-v-predictions-decoding-2305a6e4c7a1
    """
    def __init__(self, dboxes:t.Tensor, variances:Tuple[float, float]=(0.1, 0.2)):
        super().__init__()
        self.var_xy, self.var_wh = variances
        # make it sensitive to .to(device,dtype) calls, but not for state_dict and training
        self.register_buffer('dboxes', dboxes.unsqueeze(0), persistent=False)

    def forward(self, x:Tuple[t.Tensor, t.Tensor]) -> Tuple[t.Tensor, t.Tensor]:
        """
        Decode box predictions from ssd and perform softmax on scores.
        Where following sizes are used:
            B = batchsize
            C = classes count
            P = priors count

        Parameters
        ----------
        x : Tuple[t.Tensor, t.Tensor]
            boxes (log-transformed, ccwh, Bx4xP) and scores (BxCxP).

        Returns
        -------
        Tuple[t.Tensor, t.Tensor]
            boxes (normalized, ltrb, BxPx4) and confidences ([0,1], BxPxC).
        """
        boxes, scores = x
        boxes = boxes.permute(0, 2, 1)
        scores = scores.permute(0, 2, 1)

        # rescale boxes by variances of prior boxes
        boxes[:, :, :2]*=self.var_xy
        boxes[:, :, 2:]*=self.var_wh

        # denormalize boxes encoded with standard deviation
        boxes[:, :, :2] = boxes[:, :, :2]*self.dboxes[:, :, 2:] + self.dboxes[:, :, :2]
        boxes[:, :, 2:] = boxes[:, :, 2:].exp()*self.dboxes[:, :, 2:]

        # transform to ltrb
        boxes[:, :, :2] -= 0.5*boxes[:, :, 2:] # lt
        boxes[:, :, 2:] += boxes[:, :, :2] # rb

        # scores will now be probabilities [0,1]
        return boxes, F.softmax(scores, dim=-1)


class FilterNMS0(nn.Module):
    """
    Original nms algorithm from the project SSD300v1.1 by NVIDIA.
    It has only minor alignments to be module compatible.
    """

    def __init__(self, iou_treshold:float=0.5, score_treshold:float=0.05, topk:int=200):
        super().__init__()
        self.iou_treshold=iou_treshold
        self.score_treshold=score_treshold
        self.topk = topk

    def forward(self, x:Tuple[t.Tensor, t.Tensor]) -> Tuple[t.Tensor, t.Tensor, t.Tensor]:
        bboxes_in, scores_in = x
        # WORKAROUND: remove batch dimension
        bboxes_in = bboxes_in.squeeze(0)
        scores_in = scores_in.squeeze(0)

        # Reference to https://github.com/amdegroot/ssd.pytorch
        bboxes_out = []
        scores_out = []
        labels_out = []

        # remove background scores
        for i, score in enumerate(scores_in[:,1:].split(1, 1)):
            score = score.squeeze(1)
            mask = score > self.score_treshold
            bboxes, score = bboxes_in[mask, :], score[mask]
            if score.size(0) == 0: continue
            score_sorted, score_idx_sorted = score.sort(dim=0)

            # select max_output indices
            score_idx_sorted = score_idx_sorted[-self.topk:]
            candidates = []

            while score_idx_sorted.numel() > 0:
                idx = score_idx_sorted[-1].item()
                bboxes_sorted = bboxes[score_idx_sorted, :]
                bboxes_idx = bboxes[idx, :].unsqueeze(dim=0)
                iou_sorted = O.box_iou(bboxes_sorted, bboxes_idx).squeeze()
                # we only need iou < criteria
                score_idx_sorted = score_idx_sorted[iou_sorted < self.iou_treshold]
                candidates.append(idx)

            bboxes_out.append(bboxes[candidates, :])
            scores_out.append(score[candidates])
            labels_out.extend([i]*len(candidates))

        if not bboxes_out:
            return t.tensor([]), t.tensor([]), t.tensor([])
        else:
            return t.cat(bboxes_out, dim=0), t.tensor(labels_out, dtype=t.uint8, device=score.device), t.cat(scores_out, dim=0)


class FilterNMS1(nn.Module):
    """
    Hybrid nms algorithm which performs class wise nms by utilizing torchvision nms operator.
    """

    def __init__(self, iou_treshold:float=0.5, score_treshold:float=0.05, topk:int=200):
        super().__init__()
        self.iou_treshold=iou_treshold
        self.score_treshold=score_treshold
        self.topk = topk

    def forward(self, x:Tuple[t.Tensor, t.Tensor]) -> Tuple[t.Tensor, t.Tensor, t.Tensor]:
        bboxes_in, scores_in = x
        # WORKAROUND: remove batch dimension
        bboxes_in = bboxes_in.squeeze(0)
        scores_in = scores_in.squeeze(0)

        # Reference to https://github.com/amdegroot/ssd.pytorch
        bboxes_out = []
        scores_out = []
        labels_out = []

        # remove background scores
        for i, score in enumerate(scores_in[:,1:].split(1, 1)):
            score = score.squeeze(1)

            # score filtering
            mask = score > self.score_treshold
            bboxes, score = bboxes_in[mask, :], score[mask]

            # topk filtering
            score, idxs = score.sort(dim=0)
            score = score[-self.topk:]
            bboxes = bboxes[idxs][-self.topk:]

            # class wise nms filtering
            candidates = O.nms(bboxes, score, self.iou_treshold)
            bboxes_out.append(bboxes[candidates, :])
            scores_out.append(score[candidates])
            labels_out.append(t.full_like(candidates, i, dtype=t.uint8, device=score.device))

        if not bboxes_out:
            return t.tensor([]), t.tensor([]), t.tensor([])
        else:
            return t.cat(bboxes_out, dim=0), t.cat(labels_out, dim=0), t.cat(scores_out, dim=0)


class TopKPerImage(nn.Module):
    """
    Keep the k detections with the highest confidences per image, e.g. after NMS.
    """
    def __init__(self, k:int):
        super().__init__()
        self.k = k

    def forward(self, x:Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        """
        Parameters
        ----------
        x : Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]
            Boxes Nx4, labels N, confidences N and batch indices N, in any order.

        Returns
        -------
        Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]
            The same, at most k per image, in input order.
        """
        boxes, labels, confs, bidx = x
        mask = rankPerImage(bidx, confs) < self.k
        return boxes[mask], labels[mask], confs[mask], bidx[mask]


class MultiLabelNMS(nn.Module):
    """
    NMS filter as NVIDIA's original (SSD300 v1.1, COCO), without loops and batch compatible by utilizing
    batched_nms from torchvision. Every prior yields one candidate per class (multi-label).
    Inspired by: https://github.com/etienne87/torch_object_rnn/blob/master/core/anchors.py
    """
    def __init__(self, iou_treshold:float=0.5, score_treshold:float=0.05, topk:int=200, max_output:int=200,
                 classwise:bool=True):
        """
        Parameters
        ----------
        iou_treshold : float, optional
            Boxes overlapping a higher scored box by more than this IoU are suppressed.
            The default is 0.5.
        score_treshold : float, optional
            Minimum class confidence of a candidate box.
            Evaluation (AP): low (e.g. 0.01), the AP needs the complete PR curve. Deployment: the operating point,
            higher values trade recall (found objects) for precision (fewer false detections).
            The default is 0.05.
        topk : int, optional
            Maximum number of candidate boxes (highest confidences) per image and class passed to NMS.
            The default is 200.
        max_output : int, optional
            Maximum number of detections (highest confidences) per image after NMS. The default is 200.
        classwise : bool, optional
            True: suppress only boxes of the same class (original behavior), so one object may be
            framed several times with different labels.
            False: suppress across all classes within an image, so each object keeps only its
            highest scored box and label; iou_treshold then also separates neighbouring objects of
            different classes. For mutually exclusive classes, SingleLabelNMS is preferable.
            The default is True.
        """
        super().__init__()
        self.iou_treshold = iou_treshold
        self.score_treshold = score_treshold
        self.topk = topk
        self.limit = TopKPerImage(max_output)
        self.classwise = classwise
        # maximum number of detections per image
        self.maxdet = max_output

    # NOTE: excluded from torch.compile: score filtering, NMS and the limit per image yield data dependent sizes
    # (graph breaks, recompilations, a synchronization anyway); compiled it was slower than eager.
    @t.compiler.disable
    def forward(self, x:Tuple[t.Tensor, t.Tensor]) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        """
        Performs NMS algorithm, class wise or across classes (see classwise), in a batched manner.
        Following format compoents are used:
            B = batchsize
            C = classes count
            P = priors count

        Parameters
        ----------
        x : Tuple[t.Tensor, t.Tensor]
            boxes (normalized, ltrb) and confidences [0,1], BxPx4, BxPxC, respectively.

        Returns
        -------
        boxes : t.Tensor
            Normalized box coordinates, ltrb, Nx4.
        labels : t.Tensor
            Class label indices, ignoring background, [0,C-2], N.
        confs : t.Tensor
            Confidences [0,1] for the corresponding labeled boxes, N.
        batchidx : t.Tensor
            Batch index for the (box, label, conf) triplet, N.
        """
        boxes, confs = x
        # fetch B(atchsize), P(riorscount), C(lassescount) ignoring background
        B, P = boxes.shape[:2]
        C = (confs.shape[-1] - 1)
        k = min(self.topk, P)

        # top-k filtering per image and class, ignoring the background score: BxCxk
        confs, prior = confs[:,:,1:].transpose(1, 2).topk(k, dim=2)
        boxes = boxes.gather(1, prior.reshape(B, C*k, 1).expand(-1, -1, 4)).reshape(-1, 4)
        # indices for batched representation: image*C + class
        indices = t.arange(B*C, device=boxes.device).view(B, C, 1).expand(-1, -1, k).reshape(-1)
        confs = confs.reshape(-1)

        # score filtering
        mask = confs > self.score_treshold
        boxes = boxes[mask]
        confs = confs[mask]
        indices = indices[mask]

        # batched nms from torchvision: groups are (image, class) or images only.
        # The kept indices are sorted by descending confidence.
        groups = indices if self.classwise else t.div(indices, C, rounding_mode='trunc')
        keep = O.batched_nms(boxes, confs, groups, self.iou_treshold)
        indices = indices[keep]
        # max_output per image
        return self.limit((boxes[keep], indices % C, confs[keep], t.div(indices, C, rounding_mode='trunc')))


class SingleLabelNMS(nn.Module):
    """
    NMS filter for mutually exclusive classes (e.g. the attribute values of the single object type person),
    without loops and batch compatible by utilizing batched_nms from torchvision.
    Differences to NVIDIA's original (see MultiLabelNMS):
        - Every prior yields only one candidate, its highest scored class (single-label), and boxes are
          suppressed across all classes: each object keeps only its highest scored box and label.
          iou_treshold then also separates neighbouring objects of different classes.
        - topk bounds the candidates (priors) per image instead of per image and class, i.e. it counts object
          hypotheses independent of the number of classes. It also bounds the output, so no max_output.
    """
    def __init__(self, iou_treshold:float=0.5, score_treshold:float=0.05, topk:int=200):
        """
        Parameters
        ----------
        iou_treshold : float, optional
            Boxes overlapping a higher scored box by more than this IoU are suppressed.
            The default is 0.5.
        score_treshold : float, optional
            Minimum confidence of a candidate box.
            Evaluation (AP): low (e.g. 0.01), the AP needs the complete PR curve. Deployment: the operating point,
            higher values trade recall (found objects) for precision (fewer false detections).
            The default is 0.05.
        topk : int, optional
            Maximum number of candidate boxes (highest confidences) per image passed to NMS. The default is 200.
        """
        super().__init__()
        self.iou_treshold = iou_treshold
        self.score_treshold = score_treshold
        self.topk = topk
        # maximum number of detections per image
        self.maxdet = topk

    # NOTE: excluded from torch.compile: score filtering, NMS and the limit per image yield data dependent sizes
    # (graph breaks, recompilations, a synchronization anyway); compiled it was slower than eager.
    @t.compiler.disable
    def forward(self, x:Tuple[t.Tensor, t.Tensor]) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        """
        Performs NMS algorithm across classes in a batched manner.
        Following format compoents are used:
            B = batchsize
            C = classes count
            P = priors count

        Parameters
        ----------
        x : Tuple[t.Tensor, t.Tensor]
            boxes (normalized, ltrb) and confidences [0,1], BxPx4, BxPxC, respectively.

        Returns
        -------
        boxes : t.Tensor
            Normalized box coordinates, ltrb, Nx4.
        labels : t.Tensor
            Class label indices, ignoring background, [0,C-2], N.
        confs : t.Tensor
            Confidences [0,1] for the corresponding labeled boxes, N.
        batchidx : t.Tensor
            Batch index for the (box, label, conf) triplet, N.
        """
        boxes, confs = x
        B, P = boxes.shape[:2]
        k = min(self.topk, P)

        # highest scored class per prior, ignoring the background score
        confs, labels = confs[:,:,1:].max(-1)
        # top-k filtering per image over the priors
        confs, prior = confs.topk(k, dim=1)
        labels = labels.gather(1, prior).reshape(-1)
        boxes = boxes.gather(1, prior.unsqueeze(-1).expand(-1, -1, 4)).reshape(-1, 4)
        batchidx = t.arange(B, device=boxes.device).unsqueeze(1).expand(-1, k).reshape(-1)
        confs = confs.reshape(-1)

        # score filtering
        mask = confs > self.score_treshold
        boxes = boxes[mask]
        confs = confs[mask]
        labels = labels[mask]
        batchidx = batchidx[mask]

        # batched nms from torchvision, groups are images (kept indices sorted by descending confidence)
        keep = O.batched_nms(boxes, confs, batchidx, self.iou_treshold)
        return boxes[keep], labels[keep], confs[keep], batchidx[keep]


class PostProcess(nn.Module):
    """
    Final format conversion for productive usage: absolute xywh boxes.
    The detections are filtered by the NMS (score_treshold, max_output) or TopKPerImage.
    """
    def __init__(self, imsize:int=300):
        super().__init__()
        self.imsize = imsize

    def forward(self, x:Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]) -> Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]:
        """
        Following format compoents are used:
            B = batchsize
            C = classes count
            P = priors count

        Parameters
        ----------
        x : Tuple[t.Tensor, t.Tensor, t.Tensor, t.Tensor]
            Boxes Nx4, labels N, confidences N and batch indices N.

        Returns
        -------
        boxes : t.Tensor
            Absolute box coordinates, xywh, Nx4.
        labels : t.Tensor
            Class label indices, ignoring background, [0,C-2], N.
        confs : t.Tensor
            Confidences [0,1] for the corresponding labeled boxes, N.
        batchidx : t.Tensor
            Batch index for the (box, label, conf) triplet, N.
        """
        boxes, labels, confs, bidx = x
        # convert to xywh and make absolute
        boxes[:,2:] -= boxes[:,:2]
        boxes *= self.imsize

        return boxes, labels, confs, bidx
