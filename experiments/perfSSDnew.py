"""
Created on Mon May 23 21:10:18 2022
@author: armin

Runtime of the own detector pipelines (SSD300, SSD301; COCO), counterpart of experiments/perfSSDorig.py:
complete pipeline (normalize, network, decoding, NMS, postprocessing) on prepared images, single image and batch,
eager and compiled. Additionally the comparison of the NMS implementations (successive vectorization).
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import os

import env

from detectors.ssd import SSDDetector
from detectors import config, defaultboxes
from data.simple import FolderSet2
from modules import transforms as TT
from modules import decoding as D
from modules import networks as N
from util.visual import plotBBoxes
from util.timing import PTimer

import torch
from torch import nn, device
from torchvision import transforms as T
from torchvision.io import decode_image, read_file


datapp = nn.Sequential(
    TT.FloatImage(device=device('cuda')),
    T.Resize([300,], antialias=True),
    T.CenterCrop(300),
)

# NMS as in the original pipeline (perfSSDorig: NVIDIA's decode_batch, criteria=0.5, max_output=20; candidates with
# score > 0.05, at most 200 per class)
def originalExtractor():
    return dict(filter=D.MultiLabelNMS(iou_treshold=0.5, score_treshold=0.05, topk=200, max_output=20))


def loadImages(n=20):
    """The first n images of TestTraffic (sorted, as perfSSDorig), 300x300, [0,1], on the gpu: nx3x300x300."""
    files = sorted(os.listdir(env.DATA_TRAFFIC))[:n]
    return torch.cat([datapp(decode_image(read_file(str(env.DATA_TRAFFIC/f)))) for f in files])


def timeDetector(detector, inputs, warmup=3):
    """Mean duration (ms) of a detection over the inputs, after warmup (includes the lazy compilation)."""
    for x in inputs[:warmup]: detector.run(x)
    duration, total = PTimer(), 0.
    for x in inputs:
        duration.begin()
        detector.run(x)
        total += duration.get()
    return total/len(inputs)


def benchmarkDecoding(n=20, warmup=5):
    """
    Benchmarking different NMS algorithms and parts of the ssd architecture.
    """
    # detectors without extractor (decoding, nms, postprocessing)
    detector0 = SSDDetector(extractor=[], optimized=True)
    detector01 = SSDDetector(extractor=[], optimized=True, modelfile=env.SSD301, network=N.SSD301())
    data = FolderSet2(env.DATA_SSD300, transform=datapp)

    decode = D.BBoxDecode(defaultboxes.xywh(**config.SSD300_Coco)).cuda()
    nms0 = D.FilterNMS0()
    nms1 = D.FilterNMS1()
    nms2 = D.MultiLabelNMS() # original behavior, as nms0 and nms1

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


def benchmarkDetectors(n=10, batch=20):
    """
    Complete detector pipelines (SSD300, SSD301; eager and compiled) on prepared images, NMS as in the original:
    mean duration of a single image detection (first n images) and of a batch detection (n times the same batch).
    The results stay on the gpu (no copy to the host), as in perfSSDorig.
    """
    images = loadImages(batch)
    single = [images[i:i+1] for i in range(n)]
    batches = [images]*n
    rows = []
    for name, modelfile, network in (('SSD300', env.SSD300, N.SSD300), ('SSD301', env.SSD301, N.SSD301)):
        t = []
        for optimized in (False, True):
            detector = SSDDetector(extractor=originalExtractor(), modelfile=modelfile, network=network(),
                                   optimized=optimized)
            t += [timeDetector(detector, single), timeDetector(detector, batches)]
        rows.append(f"    {name}  | {t[0]:8.2f} | {t[2]:8.2f} | {t[1]:8.2f} | {t[3]:8.2f}")

    rows = "\n".join(rows)
    summary = \
    f"""
    Detectors (complete pipeline, ms per detection, mean of {n}):
    -------------------------------------------------------
            | B=1                 | B={batch:<2}
            |    eager | compiled |    eager | compiled
    -------------------------------------------------------
{rows}
    """
    print(summary)


def run(i):
    """
    Simply run and plot samples from a simple dataset, utilizing the optimized detector.
    """
    detector = SSDDetector(optimized=True)
    data = FolderSet2(env.DATA_SSD300, transform=datapp)
    im, _ = data[i]
    duration = PTimer()
    duration.begin()
    boxes, classes, scores, bindex = detector.run(im)
    print(f"detections: {len(scores)}, {duration}")

    print("shape of the output tensors\n----------------------------")
    print(boxes.shape, scores.shape)
    plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector.labels)


def main():
    benchmarkDecoding()
    benchmarkDetectors()
    #run(7)
    #pass

if __name__=="__main__":
    main()
