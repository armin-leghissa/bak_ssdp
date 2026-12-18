#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 28 13:42:10 2021

@author: armin
"""


import os
import os.path as p

import env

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


if __name__ == "__main__":
    # classify the example images (TestTraffic) with NVIDIA's original SSD300 and print the timings
    classify(PerfDetector(DetectorSSD()))
