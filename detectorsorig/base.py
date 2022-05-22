#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 16 15:33:04 2021

@author: armin
"""

import torch


class Detector:
    """
    Base class for ssd family detectors.
    """


    def __init__(self, precision='fp32', accelerated=True):
        self.precision = precision
        self.accelerated = accelerated


    def labels(self):
        pass


    def prepare(self, uris):
        """
        Prepare the input data: decode images, resize and convert them to tensor.

        Parameters
        ----------
        uris : list
            List of input uris (local or remote) pointing to images.

        Returns
        -------
        inputs : list
            The resized/preprocessed input images (only important for visualizing).
        tensor : tensor
            Tensor containing the batch of input images.

        """
        pass


    def classify(self, tensor):
        pass


    def decode(self, detections, treshold):
        pass


    def process(self, uris, treshold=0.4):
        # prepare (scale to 300x300) input and create tensor from images
        inputs, tensor = self.prepare(uris)

        # running the forward pass:
        detections = self.classify(tensor)

        # decode the results
        results = self.decode(detections, treshold)
        return inputs, results


    def _batchnorm_to_float(self, module):
        """
        Converts batch norm to FP32.
        NOTE this method works in-place.
        Taken from the file: nvidiaSSD/src/entrypoints.py
        """
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm):
            module.float()
        for child in module.children():
            self._batchnorm_to_float(child)
        return module



class ProxyDetector(Detector):
    """
    Base class for detector proxies, which simply delegate to an actual detector.
    This is meant for statistic purposes or similar.
    """


    def __init__(self, detector):
        super().__init__(detector.precision, detector.accelerated)
        self.detector = detector


    def labels(self):
        return self.detector.labels()


    def prepare(self, uris):
        return self.detector.prepare(uris)


    def classify(self, tensor):
        return self.detector.classify(tensor)


    def decode(self, detections, treshold=0.4):
        return self.detector.decode(detections, treshold)
