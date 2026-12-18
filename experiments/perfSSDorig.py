#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 28 13:42:10 2021

@author: armin

Runtime of NVIDIA's original SSD300 pipeline (detectorsorig), counterpart of experiments/perfSSDnew.py:
network and decoding with NMS on prepared images (preprocessing not timed), single image and batch.
Optionally plots the classified example images.
"""


import os
import os.path as p

import env
import numpy as np
import torch

from util.timing import PTimer
from detectorsorig.util import prepare_input

from matplotlib import pyplot as plt
from matplotlib import patches

#from detectors.simple import SSD
from detectorsorig.ssd import DetectorSSD
from detectorsorig.perf import PerfDetector


def show_results(images, results, labels):
    for iidx, res in enumerate(results):
        fig, ax = plt.subplots(1)

        # show denormalized image
        image = images[iidx]/2+0.5
        ax.imshow(image)

        # fetch detected objects
        boxes, classes, confidences = res

        for i, box in enumerate(boxes):
            l,b,r,t = box
            x,y,w,h = [val*300 for val in [l,b,r-l, t-b]]
            rect = patches.Rectangle((x,y), w, h, linewidth=1, zorder=10, edgecolor='#00ff00', facecolor='none')
            ax.add_patch(rect)
            ax.text(
                x+5,y-7,
                '{} {:.0f}%'.format(labels[classes[i]-1], confidences[i]*100),
                color="white",
                bbox=dict(facecolor='green', edgecolor="none", alpha=0.3)
            )
    plt.show()


def classify(ssd, location=env.DATA_TRAFFIC, treshold=0.4):
    if os.path.isfile(location):
        uris = [location]
    elif os.path.isdir(location):
        uris = [p.join(location, f) for f in os.listdir(location)]
    else:
        print(f"Error: Not a valid location: \"{location}\"")
        return -1

    inputs, results = ssd.process(uris, treshold)
    if isinstance(ssd, PerfDetector): ssd.printstats()
    show_results(inputs, results, ssd.labels())


def loadImages(n=20):
    """The first n images of TestTraffic (sorted, as perfSSDnew), prepared as in DetectorSSD: nx3x300x300 on the gpu."""
    files = sorted(os.listdir(env.DATA_TRAFFIC))[:n]
    inputs = np.array([prepare_input(p.join(env.DATA_TRAFFIC, f)) for f in files]).transpose(0, 3, 1, 2)
    return torch.from_numpy(inputs).float().contiguous().cuda()


def benchmark(n=10, batch=20, warmup=3):
    """
    Complete detector pipeline (network, decoding with NMS) of DetectorSSD on prepared images:
    mean duration of a single image detection (first n images) and of a batch detection (n times the same batch).
    The results stay on the gpu (no copy to the host and no treshold filter, as in perfSSDnew).
    """
    detector = DetectorSSD()
    images = loadImages(batch)

    def detect(x):
        ploc, plabel = [v.float() for v in detector.classify(x)]
        return detector.encoder.decode_batch(ploc, plabel, criteria=0.5, max_output=20)

    def timeit(inputs):
        for x in inputs[:warmup]: detect(x)
        duration, total = PTimer(), 0.
        for x in inputs:
            duration.begin()
            detect(x)
            total += duration.get()
        return total/len(inputs)

    t1 = timeit([images[i:i+1] for i in range(n)])
    tb = timeit([images]*n)
    print(f"""
    Original detector (complete pipeline, ms per detection, mean of {n}):
    -------------------------------------
             | B=1      | B={batch:<2}
    -------------------------------------
    SSD300   | {t1:8.2f} | {tb:8.2f}
    """)


if __name__ == "__main__":
    PLOT = False
    benchmark()
    # classify and plot the example images (TestTraffic), optional
    if PLOT: classify(DetectorSSD())
