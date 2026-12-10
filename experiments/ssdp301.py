"""
Created on Sat Jul  9 15:56:51 2022
@author: armin

Testing and experimenting with ssdp network.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from detectors.ssd import SSDDetector
from data.pdestre import PDESTREImg, M, L, A
from modules import transforms as TT
from modules import containers as C
from modules import networks as N
from modules import decoding as D
from util.visual import plotBBoxes, plotBBoxesGT
from util.timing import PTimer

from torch import device

# trained model variants: snapshot names, i.e. str() of the training Parameters (see SSDTrainer.save()).
variants=(
    'f_accessories_e3-b32-l3m3-w1m2',
    'f_body_e3-b32-l3m3-w1m2',
    'f_ethnicity_e3-b32-l3m3-w1m2',
    'f_gender_e3-b32-l3m3-w1m2',
)

variant = variants[1]
# the attribute is part of the snapshot name: '<mode>_<attribute>_e..-b..-l..-w..'
attrib = A.index(variant.split('_')[1])
labels = L.labels(attrib)
nlabels = L.size(attrib)+1
model = env.getSSDPPath(variant)

# special preprocessor for ssd data (supports tuple of tensors).
# NOTE: no normalization here, the detector normalizes its input.
datapp = C.Sequential(
    TT.SSDFloatImage(device=device('cuda')),
    TT.SSDInfDataPreprocess(
        getlabels=TT.LabelEncodeSimple(attribute=attrib),
        crop=TT.SSDCenterRandCrop(smean=325, ssigma=8),
    ),
)

extractor = dict(
    filter=D.SingleLabelNMS(iou_treshold=0.3, score_treshold=0.05, topk=400),
    postprocess=D.PostProcess(topk=0, minprob=0.15)
)

# ssdp detector for analyzing
#detector = SSDDetector(modelfile=env.SSDP301, network=N.SSD301(nlabels=4), extractor=[] )
# ssdp detector for productive usage
detector = SSDDetector(modelfile=model, network=N.SSD301(nlabels=nlabels), extractor=extractor)
data = PDESTREImg(
    env.DATA_PDESTRE,
    transform=datapp,
    size='1920',
    mode=M.Complete,
    #split=0.8,
)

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
    run(2456)
    run(11400)
    run(1234)
    run(2234)
    run(3234)
    run(4234)
    run(5234)
    # view(88153)
    # view(2456)
    # view(11400)
    # view(1234)
    # view(2234)
    # view(3234)
    # view(4234)
    # view(5234)
    #analyze(88153)
    #view(88153)


if __name__=="__main__":
    main()
