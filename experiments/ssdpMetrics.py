"""
Created on Sat Dec 12 2026
@author: armin

Comparison of trained ssdp models on the same test images: metrics as table, optionally PR curves.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1

Two groups of metrics:
    - AP protocol (independent of the operating point, as in the trainer): mAP@0.5 over the attribute classes,
      person AP@0.5 (class-agnostic).
    - Deployment operating point (as in ssdp301): precision, recall and F1 of the attribute (box and label) and of
      the person (box only), pooled over the classes.
NOTE: models trained before the split per video (2026-12-20) used an unseeded split per frame, so the test images
here may contain their training images: their values are optimistic, suitable for comparing models only.
"""


import numpy as np
import torch as t
from torch.utils.data import DataLoader

import env

from data.pdestre import PDESTREImg, M, A
from modules import transforms as TT
from detectors.factory import createSSD, Learning, modelAttribute
from modules import decoding as D
from modules import metrics as MT
from detectors import config, defaultboxes
from util.visual import plotValues


# trained model variants: model names, by default str() of the training Parameters (see SSDTrainer.train()).
variants=(
    'f_gender_e3-b32-l3m3-w1m2',
    'f_body_e3-b32-l3m3-w1m2',
    'f_ethnicity_e3-b32-l3m3-w1m2',
    'f_accessories_e3-b32-l3m3-w1m2',
)

# AP protocol, as the metric of the trainer
EVAL_NMS = dict(iou_treshold=0.5, score_treshold=0.01, topk=300)
# deployment operating point, as the detector in ssdp301
DEPLOY_NMS = dict(iou_treshold=0.4, score_treshold=0.25, topk=300)
# NMS for the PR curves: the operating point with a low score treshold (complete curve);
# the operating point itself is read off the curve at DEPLOY_NMS['score_treshold']
# (same detections as with the treshold in the NMS, see decoding.PostProcess).
CURVE_NMS = {**DEPLOY_NMS, 'score_treshold': 0.01}

SEED = 0
# plot grids (direct sampling, no smoothing): recall points as for the AP (COCO), score tresholds
RECALL_POINTS = 101
SCORE_STEP = 0.005
BATCHSIZE = 64

COLUMNS = ('mAP', 'pAP', 'P', 'R', 'F1', 'pP', 'pR', 'pF1')


def loadTestset():
    """
    Complete test set (all frames of the test videos, the evaluation in ssdpTrain uses every 10th frame), labels of
    all attributes; the split seed of the dataset: the same videos as in training.
    """
    return PDESTREImg(
        env.DATA_PDESTRE,
        transform=TT.SSDTrainEvalDataPreprocess(crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)),
        size='1920',
        mode=M.Testing,
        split=0.8,
    )


class Candidate:
    """A trained model with its label selection and metrics (AP protocol, PR curves)."""
    def __init__(self, variant:str, capacity:int):
        self.name = variant
        path = env.getModelPath(variant)
        self.attribute = modelAttribute(path)
        self.network, labels = createSSD(Learning.Inference, path=path)
        classes = len(labels)
        self.network.cuda().eval()
        self.preprocess = TT.SSDEvalPP(getlabels=A.index(self.attribute))
        decode = D.BBoxDecode(defaultboxes.xywh(**config.SSD300_PDESTRE))
        self.evaluation = MT.DetectionMetrics(decode, D.SingleLabelNMS(**EVAL_NMS), classes, capacity).cuda()
        self.curve = MT.DetectionMetrics(decode, D.SingleLabelNMS(**CURVE_NMS), classes, capacity).cuda()

    def __call__(self, fbc):
        """Evaluate one batch (labels of all attributes)."""
        frames, gboxes, glabels = self.preprocess(fbc)
        plocs, pscores = self.network(frames)
        # NOTE: the decoding works in-place on the box predictions
        self.evaluation((plocs.clone(), pscores), (gboxes, glabels))
        self.curve((plocs, pscores), (gboxes, glabels))

    def results(self, score:float=DEPLOY_NMS['score_treshold']):
        """
        Metrics (see COLUMNS) and the PR curves (CURVE_NMS).

        Returns
        -------
        values : np.ndarray
            mAP, pAP, then precision, recall, F1 at the score treshold: attribute, person; 8.
        confs : np.ndarray
            Confidences of the detections (CURVE_NMS), descending, N.
        pr : np.ndarray
            Attribute precision and recall, person precision and recall, 4xN.
        """
        ap = self.evaluation.compute()[0].cpu().numpy()
        confs, pr = (x.cpu().numpy() for x in self.curve.precisionRecall())
        # last detection with a score at or above the treshold
        n = max(int((confs >= score).sum()), 1)
        P, R = pr[0::2, n-1], pr[1::2, n-1]
        F1 = 2*P*R / np.maximum(P+R, 1e-12)
        values = np.concatenate([ap, np.stack([P, R, F1], 1).reshape(-1)])
        return values, confs, pr


def evaluate(variants=variants, seed:int=SEED):
    """
    Evaluate all models in one pass over the test set: every model sees the same batches (also the same random
    crops), each batch is loaded once.

    Returns
    -------
    list
        Candidates with accumulated metrics.
    """
    data = loadTestset()
    t.manual_seed(seed)
    candidates = [Candidate(v, len(data)) for v in variants]
    with t.no_grad():
        for fbc in DataLoader(data, batch_size=BATCHSIZE, pin_memory=True, num_workers=4):
            for c in candidates:
                c(fbc)
    print(f"test images: {len(data)}, seed: {seed}")
    return candidates


def table(candidates, latex:bool=False):
    """Print the metrics table, optionally in LaTeX format (booktabs)."""
    rows = [(c.name, c.results()[0]) for c in candidates]
    w = max(len(n) for n, _ in rows)
    if latex:
        print(r"\begin{tabular}{l" + "r"*len(COLUMNS) + "}")
        print(r"\toprule")
        print(" & ".join(["Modell", *COLUMNS]) + r" \\")
        print(r"\midrule")
        for n, v in rows:
            print(" & ".join([n.replace('_', r'\_'), *(f"{x:.3f}" for x in v)]) + r" \\")
        print(r"\bottomrule")
        print(r"\end{tabular}")
    else:
        print(f"{'model':<{w}}  " + "  ".join(f"{c:>5}" for c in COLUMNS))
        for n, v in rows:
            print(f"{n:<{w}}  " + "  ".join(f"{x:5.3f}" for x in v))
    print(f"AP@0.5: NMS {EVAL_NMS}; P/R/F1: NMS {DEPLOY_NMS}; p: person (box only)")


def _curve(candidate, person:bool, score:float=DEPLOY_NMS['score_treshold']):
    """Scores, precision, recall and F1 per score treshold (attribute or person) and the index of the operating point."""
    _, confs, pr = candidate.results()
    P, R = pr[2:] if person else pr[:2]
    F1 = 2*P*R / np.maximum(P+R, 1e-12)
    return confs, P, R, F1, max(int((confs >= score).sum()), 1) - 1


def _sampleEnvelope(P, R, points:int=RECALL_POINTS):
    """
    Monotone envelope of the PR curve (maximum precision at equal or higher recall), sampled at equidistant recall
    points as for the AP: precision at the first point reaching each recall, only the reached recall points.
    """
    P = np.maximum.accumulate(P[::-1])[::-1]
    rs = np.linspace(0, 1, points)
    j = np.searchsorted(R, rs, side='left')
    reached = j < len(R)
    return rs[reached], P[j[reached]]


def _sampleScores(confs, values, step:float=SCORE_STEP):
    """Values (per detection, descending confidence) at equidistant score tresholds: all detections >= treshold."""
    ts = np.arange(step, 1, step)
    # number of detections with a score >= treshold (confs descending)
    n = np.searchsorted(-confs, -ts, side='right')
    valid = n > 0
    return ts[valid], values[n[valid] - 1]


def plotPR(candidates, person:bool=False, path=None):
    """
    Plot the PR curves (CURVE_NMS, pooled over the classes, monotone envelope sampled at RECALL_POINTS) of the
    models, with the operating point (DEPLOY_NMS) marked.

    Parameters
    ----------
    candidates : list
        Evaluated candidates, see evaluate().
    person : bool, optional
        True: person (box only), False: attribute (box and label). The default is False.
    path : pathlib.Path or str, optional
        File for saving the plot (e.g. pdf). The default is None.
    """
    curves, markers = [], []
    for c in candidates:
        _, P, R, F1, i = _curve(c, person)
        # the marker is the operating point itself (see table), it may lie slightly below the envelope.
        curves.append((_sampleEnvelope(P, R), f'{c.attribute}={F1[i]:.2f}'))
        markers.append((R[i], P[i]))
    plotValues(
        None,
        *curves,
        xlab='recall',
        ylab='precision',
        title=f"{'person' if person else 'attribute'} PR (F1 at score {DEPLOY_NMS['score_treshold']})",
        ylim=(0.3, 1.0),
        tabular=True,
        markers=markers,
        path=path,
        block=False,
    )


def plotF1(candidates, person:bool=False, path=None):
    """
    Plot F1 over the score treshold (CURVE_NMS, pooled over the classes, sampled in SCORE_STEP) of the models,
    with the operating point (DEPLOY_NMS) marked: shows the choice of the treshold.

    Parameters
    ----------
    candidates : list
        Evaluated candidates, see evaluate().
    person : bool, optional
        True: person (box only), False: attribute (box and label). The default is False.
    path : pathlib.Path or str, optional
        File for saving the plot (e.g. pdf). The default is None.
    """
    curves, markers = [], []
    for c in candidates:
        confs, _, _, F1, i = _curve(c, person)
        # legend: treshold of the F1 maximum (exact, not sampled)
        curves.append((_sampleScores(confs, F1), f'{c.attribute}={confs[F1.argmax()]:.2f}'))
        markers.append((confs[i], F1[i]))
    plotValues(
        None,
        *curves,
        xlab='score treshold',
        ylab='F1',
        title=f"{'person' if person else 'attribute'} F1 (treshold of max, operating point {DEPLOY_NMS['score_treshold']})",
        ylim=(0, 1.0),
        tabular=True,
        markers=markers,
        path=path,
        block=False,
    )


def main():
    candidates = evaluate()
    table(candidates)
    #table(candidates, latex=True)
    plotPR(candidates, path=env.getPlotPath('attribute_PR', env.PLOT_METRIC))
    plotPR(candidates, person=True, path=env.getPlotPath('person_PR', env.PLOT_METRIC))
    plotF1(candidates, path=env.getPlotPath('attribute_F1', env.PLOT_METRIC))
    plotF1(candidates, person=True, path=env.getPlotPath('person_F1', env.PLOT_METRIC))


if __name__=="__main__":
    main()
