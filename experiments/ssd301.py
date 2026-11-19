"""
Created on Tue Jun 14 22:36:45 2022
@author: armin

Simple test and playground for SSD301 version and pdestre.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env

from detectors.ssd import SSDDetector
from data.simple import FolderSet2
from data.pdestre import PDESTREImg, L, A
from modules import transforms as TT
from modules import containers as C
from modules import networks as N
from util.visual import plotBBoxes, plotBBoxesGT
from util.timing import PTimer

from torch import nn, device
from torchvision import transforms as T


# preprocessor for inference on simple img-only data
datapp_si = nn.Sequential(
    TT.FloatImage(device=device('cuda')),
    T.Resize([300,], antialias=True),
    T.CenterCrop(300),
)

# special preprocessor for view pdestre data (supports tuple of tensors)
datapp_pv = C.Sequential(
    TT.SSDFloatImage(device=device('cuda')),
    TT.SSDTrainEvalDataPreprocess(
        getlabels=TT.LabelEncodeSimple(attribute=A.accessories),
        crop=TT.SSDCenterRandCrop(smean=315, ssigma=9),
    ),
    TT.SSDTrainPP(),
)

# preprocessor for inference on pedestre data: no augmentation, no normalization (done by the detector)
datapp_pi = C.Sequential(
    TT.SSDFloatImage(device=device('cuda')),
    TT.SSDInfDataPreprocess(
        getlabels=TT.LabelEncodeSimple(attribute=A.accessories),
        crop=TT.SSDCenterRandCrop(smean=315, ssigma=9),
    ),
)

detector = SSDDetector(modelfile=env.SSD301, network=N.SSD301())
data_si = FolderSet2(env.DATA_SSD300, transform=datapp_si)
data_pv = PDESTREImg(env.DATA_PDESTRE, transform=datapp_pv)
data_pi = PDESTREImg(env.DATA_PDESTRE, transform=datapp_pi)

duration = PTimer()


def viewp(i):
    """
    test the augmentation pipeline (just view) on pdestre dataset.
    """
    duration.begin()
    im, b, c = data_pv[i]
    print(f"fetch image: {duration}")
    plotBBoxesGT(im, boxes=b, classes=c, labels=L.accessories)


def runs(i):
    """
    Run and plot inference on a simple dataset.
    """
    duration.begin()
    im, _ = data_si[i]
    print(f"fetch image: {duration}")
    boxes, classes, scores, bindex = detector.run(im)
    print(f"detections: {len(scores)}, {duration}")
    plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector.labels)


def runp(i):
    """
    Run and plot inference on pdestre dataset.
    """
    duration.begin()
    im, _, _ = data_pi[i]
    print(f"fetch image: {duration}")
    boxes, classes, scores, bindex = detector.run(im)
    print(f"detections: {len(scores)}, {duration}")
    plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector.labels)


def main():
    # inference on pdestre dataset:
    runp(1000)
    # inference on a simple, img-only dataset:
    runs(3)
    viewp(1000)


if __name__=="__main__":
    main()
