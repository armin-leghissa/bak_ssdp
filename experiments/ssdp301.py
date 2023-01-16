"""
Created on Sat Jul  9 15:56:51 2022
@author: armin

Testing and experimenting with ssdp network.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from detectors.ssd import SSDDetector
from data.pdestre import PDESTREImg, L
from modules import transforms as TT
from modules import containers as C
from modules import networks as N
from util.visual import plotBBoxes, plotBBoxesGT
from util.timing import PTimer

from torch import device

attrib = A.gender
labels = L.labels(attrib)
nlabels = L.size(attrib)+1

# special preprocessor for ssd data (supports tuple of tensors)
datapp = C.Sequential(
    TT.SSDFloatImage(device=device('cuda')),
    TT.SSDInfDataPreprocess(
        getlabels=TT.LabelEncodeSimple(attribute=attrib),
        crop=TT.SSDCenterRandCrop(ymean=0.8, smean=300, ssigma=0),
    ),
    TT.SSDEvalPP(),
)

# ssdp detector for 'body' attribute, nlabels=4, including background label.
#detector = SSDDetector(optimized=False, modelfile=env.SSDP301, network=N.SSD301(nlabels=4), postprocess=[] )
detector = SSDDetector(optimized=False, modelfile=env.SSDP301u1, network=N.SSD301(nlabels=4))
data = PDESTREImg(env.DATA_PDESTRE, transform=datapp)

duration = PTimer()


def view(i):
    """
    test the augmentation pipeline.
    """
    duration.begin()
    im, b, c = data[i]
    print(f"fetch image: {duration}")
    plotBBoxesGT(im, boxes=b, classes=c, labels=labels)


def analyze(i):
    """
    Simply run the detector without postprocessing and analyze output.
    NOTE: uncomment detector init with empty postprocess parameter.
    """
    duration.begin()
    im, _, _ = data[i]
    print(f"fetch image: {duration}")
    boxes, confideces = detector.run(im)
    print(f"detection: {duration}")
    print("Boxes      :", boxes.shape)
    print("Confidences:", confideces.shape)


def run(i):
    """
    Run and plot samples from pdestre dataset.
    """
    duration.begin()
    im, _, _ = data[i]
    print(f"fetch image: {duration}")
    boxes, classes, scores, bindex = detector.run(im)
    print(f"detections: {len(scores)}, {duration}")
    plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector.labels)


def main():
    run(88153)
    #analyze(88153)
    #view(88153)


if __name__=="__main__":
    main()
