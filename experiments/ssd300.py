"""
Created on Mon May 23 21:10:18 2022
@author: armin

This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from detectors.ssd import SSDDetector
from detectors import config, defaultboxes
from data.simple import FolderSet2
from modules import transforms as TT
from modules import decoding as D
from modules import networks as N
from util.visual import plotBBoxes
from util.timing import PTimer

from torch import nn, device
from torchvision import transforms as T


datapp = nn.Sequential(
    TT.FloatImage(device=device('cuda')),
    T.Resize([300,], antialias=True),
    T.CenterCrop(300),
)

# detector without extractor (decoding, nms, postprocessing) for benchmarking
detector0 = SSDDetector(extractor=[], optimized=True)
detector01 = SSDDetector(extractor=[], optimized=True, modelfile=env.SSD301, network=N.SSD301())
# detectors for full testing
detector1 = SSDDetector(optimized=False)
detector2 = SSDDetector(optimized=True)
detector21 = SSDDetector(optimized=True, modelfile=env.SSD301, network=N.SSD301())

data = FolderSet2(env.DATA_SSD300, transform=datapp)


def benchmarkDecoding(n=20, warmup=5):
    """
    Benchmarking different NMS algorithms and parts of the ssd architecture.
    """

    decode = D.BBoxDecode(defaultboxes.xywh(**config.SSD300_Coco)).cuda()
    nms0 = D.FilterNMS0()
    nms1 = D.FilterNMS1()
    nms2 = D.FilterNMS2(classwise=True) # class wise, as nms0 and nms1

    for i in range(warmup):
        im, _ = data[i%len(data)]
        boxes, scores = detector0.run(im)
        boxes, scores = detector01.run(im)
        boxes, scores = decode((boxes, scores))
        nms0((boxes, scores))
        nms1((boxes, scores))
        nms2((boxes, scores))

    tn, tn1, td, t0, t1, t2 = 0, 0, 0, 0, 0, 0
    for i in range(n):
        im, _ = data[i%len(data)]
        duration = PTimer()
        duration.begin()
        boxes, scores = detector0.run(im)
        tn+=duration.get()
        boxes, scores = detector01.run(im)
        tn1+=duration.get()
        boxes, scores = decode((boxes, scores))
        td+=duration.get()
        nms0((boxes, scores))
        t0+=duration.get()
        nms1((boxes, scores))
        t1+=duration.get()
        nms2((boxes, scores))
        t2+=duration.get()

    tn/=n
    tn1/=n
    td/=n
    t0/=n
    t1/=n
    t2/=n
    ts2 = tn+td+t2
    ts0 = tn+td+t0
    summary = \
    f"""
    Summary:
    ---------------------------------
    exec ssd300        : {tn:.02f} ms
    exec ssd301        : {tn1:.02f} ms
    exec bbox decoding : {td: .02f} ms
    exec nms version 0 : {t0:.02f} ms
    exec nms version 1 : {t1:.02f} ms
    exec nms version 2 : {t2: .02f} ms
    ---------------------------------
    sum  with nms0     : {ts0:.02f} ms
    sum  with nms2     : {ts2:.02f} ms

    """
    print(summary)


def benchmarkDetectors(n=20, warmup=7):
    """
    Benchmarking optimized and unoptimized detector.
    NOTE: for some reason, the first run produces *very bad* results, despite warmup.
          simply rerun the function within the virtual console works.
    """
    t1, t2, t21 = 0, 0, 0

    # detector 1
    for i in range(warmup):
        im, _ = data[i%len(data)]
        detector1.run(im)

    for i in range(n):
        im, _ = data[i%len(data)]
        duration = PTimer()
        duration.begin()
        detector1.run(im)
        t1+=duration.get()

    # detector 2
    for i in range(warmup):
        im, _ = data[i%len(data)]
        detector2.run(im)

    for i in range(n):
        im, _ = data[i%len(data)]
        duration = PTimer()
        duration.begin()
        detector2.run(im)
        t2+=duration.get()

    # detector 21
    for i in range(warmup):
        im, _ = data[i%len(data)]
        detector21.run(im)

    for i in range(n):
        im, _ = data[i%len(data)]
        duration = PTimer()
        duration.begin()
        detector21.run(im)
        t21+=duration.get()

    t1/=n
    t2/=n
    t21/=n
    diff1 = t1-t2
    diff2 = t1-t21
    summary = \
    f"""
    Summary:
    ---------------------------------
    exec ssd300 unoptimized  : {t1:.02f} ms
    exec ssd300 jit compiled : {t2:.02f} ms
    exec ssd301 jit compiled : {t21:.02f} ms
    ---------------------------------
    difference 300           : {diff1:.02f} ms
    difference 301           : {diff2:.02f} ms
    """
    print(summary)


def run(i, detector=detector2):
    """
    Simply run and plot samples from a simple dataset, utilizing the optimized detector.
    """
    im, _ = data[i]
    duration = PTimer()
    duration.begin()
    boxes, classes, scores, bindex = detector.run(im)
    print(f"detections: {len(scores)}, {duration}")

    print("shape of the output tensors\n----------------------------")
    print(boxes.shape, scores.shape)
    plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector1.labels)


def main():
    #benchmarkDecoding()
    benchmarkDetectors()
    #run(7)
    #pass

if __name__=="__main__":
    main()
