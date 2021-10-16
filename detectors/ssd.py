#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 16 16:46:22 2021

@author: armin
"""

from detectors.base import Detector


class DetectorSSD(Detector):
    """
    Customized SSD detector which allows complete control over the internals of the SSD building blocks.
    """

    def __init__(self, precision='fp32', accelerate=True):
        super().__init__(precision, accelerate)

    def prepare(self, uris):
        pass

    def classify(self, tensor):
        pass

    def decode(self, detections, treshold):
        pass
