"""
Created on Sun Dec 20 2026
@author: armin

Validation of the own AP implementation (modules.metrics.DetectionMetrics) against pycocotools (COCOeval).
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1

Both evaluate exactly the same detections (network, decoding and NMS of the AP protocol, as in ssdpMetrics) and the
same ground truth: mAP@0.5 over the attribute classes (class-aware) and person AP@0.5 (class-agnostic, COCOeval
with useCats=0). COCOeval is restricted to the protocol: IoU 0.5, one area range (all), maxDets = topk of the NMS,
101 recall points. The pycocotools values are the reported ones (see table(latex=True)).
Requires pycocotools.
"""


import contextlib
import io

import numpy as np
import torch as t
from torch.utils.data import DataLoader
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

import env

from data.pdestre import A
from modules import transforms as TT
from modules import decoding as D
from modules import metrics as MT
from detectors import config, defaultboxes
from detectors.factory import createSSD, Learning
from experiments.ssdpMetrics import variants, loadTestset, EVAL_NMS, SEED, BATCHSIZE


# image size for the absolute COCO boxes (the IoU does not depend on it)
SIZE = 300.


class Candidate:
    """A trained model: own metric and the detections and ground truth in COCO format."""
    def __init__(self, variant:str, capacity:int):
        self.name = variant
        # the attribute is part of the snapshot name: '<mode>_<attribute>_e..-b..-l..-w..'
        self.attribute = variant.split('_')[1]
        self.network, self.labels = createSSD(Learning.Inference, path=env.getSSDPPath(variant))
        self.network.cuda().eval()
        self.preprocess = TT.SSDEvalPP(getlabels=A.index(self.attribute))
        self.decode = D.BBoxDecode(defaultboxes.xywh(**config.SSD300_PDESTRE)).cuda()
        self.filter = D.SingleLabelNMS(**EVAL_NMS)
        self.metrics = MT.DetectionMetrics(self.decode, self.filter, len(self.labels), capacity).cuda()
        self.images = 0
        self.gts, self.dets = [], []

    def __call__(self, fbc):
        """Evaluate one batch (labels of all attributes) with the own metric, collect it for COCOeval."""
        frames, gboxes, glabels = self.preprocess(fbc)
        plocs, pscores = self.network(frames)
        # NOTE: the decoding works in-place on the box predictions: the own metric gets a copy.
        self.metrics((plocs.clone(), pscores), (gboxes, glabels))
        boxes, labels, confs, bidx = self.filter(self.decode((plocs, pscores)))

        B = frames.shape[0]
        ids = self.images + np.arange(B)
        # ground truth: rows (image id, ltrb, category), padding (label 0) excluded; categories 1-based
        g = glabels.cpu().numpy()
        b, m = np.nonzero(g)
        self.gts.append(np.column_stack([ids[b], gboxes.cpu().numpy()[b, m], g[b, m]]))
        # detections: rows (image id, ltrb, score, category); labels 0-based
        self.dets.append(np.column_stack([ids[bidx.cpu().numpy()], boxes.cpu().numpy(),
                                          confs.cpu().numpy(), labels.cpu().numpy() + 1]))
        self.images += B

    def own(self):
        """mAP, person AP and AP per class of the own metric."""
        metrics, ap = self.metrics.compute()
        return (*metrics.cpu().numpy().astype(float), ap.cpu().numpy().astype(float))

    def coco(self):
        """mAP, person AP and AP per class (NaN without ground truth) of pycocotools on the same data."""
        gts, dets = np.concatenate(self.gts), np.concatenate(self.dets)
        categories = len(self.labels)

        def xywh(ltrb):
            return np.column_stack([ltrb[:, :2], ltrb[:, 2:] - ltrb[:, :2]]) * SIZE

        gbox, dbox = xywh(gts[:, 1:5]), xywh(dets[:, 1:5])
        data = {
            'images': [{'id': i} for i in range(self.images)],
            'categories': [{'id': c} for c in range(1, categories + 1)],
            'annotations': [
                {'id': k + 1, 'image_id': int(i), 'category_id': int(c), 'bbox': box.tolist(),
                 'area': float(box[2]*box[3]), 'iscrowd': 0}
                for k, (i, c, box) in enumerate(zip(gts[:, 0], gts[:, 5], gbox))
            ],
        }
        # COCO prints its progress: silenced
        with contextlib.redirect_stdout(io.StringIO()):
            gt = COCO()
            gt.dataset = data
            gt.createIndex()
            dt = gt.loadRes(np.column_stack([dets[:, 0], dbox, dets[:, 5], dets[:, 6]]))
            precisions = []
            for useCats in (1, 0):
                e = COCOeval(gt, dt, 'bbox')
                e.params.iouThrs = np.array([0.5])
                e.params.areaRng = [[0, 1e10]]
                e.params.areaRngLbl = ['all']
                e.params.maxDets = [self.filter.maxdet]
                e.params.useCats = useCats
                e.evaluate()
                e.accumulate()
                # precision: TxRxKxAxM, -1 for categories without ground truth
                precisions.append(e.eval['precision'][0, :, :, 0, 0])

        p = precisions[0]
        ap = np.where((p > -1).all(0), p.mean(0), np.nan)
        pap = precisions[1][:, 0].mean()
        return float(np.nanmean(ap)), float(pap), ap


def evaluate(variants=variants, seed:int=SEED):
    """Evaluate all models in one pass over the test set (same batches and random crops as in ssdpMetrics)."""
    data = loadTestset(seed)
    t.manual_seed(seed)
    candidates = [Candidate(v, len(data)) for v in variants]
    with t.no_grad():
        for fbc in DataLoader(data, batch_size=BATCHSIZE, pin_memory=True, num_workers=4):
            for c in candidates:
                c(fbc)
    print(f"test images: {len(data)}, seed: {seed}")
    return candidates


def compare(candidates):
    """Print own and pycocotools values with their differences (AP@0.5)."""
    rows = []
    w = max(len(c.name) for c in candidates)
    print(f"{'model':<{w}}  {'mAP own':>8} {'coco':>8} {'diff':>9}   {'pAP own':>8} {'coco':>8} {'diff':>9}   "
          f"{'max class diff':>14}")
    for c in candidates:
        omap, opap, oap = c.own()
        cmap, cpap, cap = c.coco()
        has = ~np.isnan(cap)
        dclass = np.abs(oap[has] - cap[has]).max()
        rows.append((c.name, cmap, cpap))
        print(f"{c.name:<{w}}  {omap:8.5f} {cmap:8.5f} {omap-cmap:+9.2e}   {opap:8.5f} {cpap:8.5f} {opap-cpap:+9.2e}   "
              f"{dclass:14.2e}")
    print(f"AP@0.5, NMS {EVAL_NMS}; own: DetectionMetrics, coco: pycocotools COCOeval")
    return rows


def table(rows):
    """LaTeX table (booktabs) of the pycocotools values: the reported ones."""
    print(r"\begin{tabular}{lrr}")
    print(r"\toprule")
    print(r"Modell & mAP@0,5 & Personen-AP@0,5 \\")
    print(r"\midrule")
    for n, m, p in rows:
        print(f"{n.replace('_', r'\_')} & {m:.3f} & {p:.3f} \\\\")
    print(r"\bottomrule")
    print(r"\end{tabular}")


def main():
    rows = compare(evaluate())
    #table(rows)


if __name__=="__main__":
    main()
