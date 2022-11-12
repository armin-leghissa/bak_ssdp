"""
Created on Tue Jun 14 22:36:45 2022
@author: armin

Simple test and playground for SSD301 version and pdestre.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env

from detectors.ssd import SSDDetector
from data.simple import FolderSet2
from data.pdestre import PDESTREVid, L, A
from modules import transforms as TT
from modules import containers as C
from modules import networks as N
from util.visual import plotBBoxes
from util.timing import PTimer

from torch import nn, device
from torchvision import transforms as T


# preprocessor for img-only data
datapp = nn.Sequential(
    TT.FloatImage(device=device('cuda')),
    T.Resize([300,], antialias=True),
    T.CenterCrop(300),
)

# special preprocessor for ssd data (supports tuple of tensors)
data5pp = C.Sequential(
    TT.SSDFloatImage(device=device('cuda')),
    TT.SSDTrainEvalDataPreprocess(
        getlabels=TT.LabelEncodeSimple(attribute=A.accessories),
        crop=TT.SSDBottomRandCrop(smean=0.6),
    ),
    TT.SSDTrainPP(),
)

detector = SSDDetector(optimized=True, modelfile=env.SSD301, network=N.SSD301())
#detector = SSDDetector(optimized=True) # original, unified ssd300 for comparison
data = FolderSet2(env.DATA_1TEST, transform=datapp)
data5 = PDESTREVid(env.DATA_PDESTRE, transform=data5pp)

duration = PTimer()


def view(i):
    """
    test the augmentation pipeline.
    """
    duration.begin()
    im, b, c = data5[i]
    print(f"fetch image: {duration}")
    plotBBoxes(im, boxes=b, classes=c, labels=L.accessories, relative=True)


def run(i):
    """
    Run and plot samples from a simple dataset.
    """
    duration.begin()
    im, _ = data[i]
    print(f"fetch image: {duration}")
    boxes, classes, scores, bindex = detector.run(im)
    print(f"detections: {len(scores)}, {duration}")
    plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector.labels, relative=True)


def run5(i):
    """
    Run and plot samples from pdestre dataset.
    """
    duration.begin()
    im, _, _ = data5[i]
    print(f"fetch image: {duration}")
    boxes, classes, scores, bindex = detector.run(im)
    print(f"detections: {len(scores)}, {duration}")
    plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector.labels, relative=True)


def main():
    #run5(7)
    view(88153)


if __name__=="__main__":
    main()
