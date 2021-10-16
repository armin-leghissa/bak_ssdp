#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 16 15:33:04 2021

@author: armin
"""

class Detector:
    """
    Base class for ssd family detectors.
    """

    def __init__(self, precision='fp32', accelerate=True):
        self.precision = precision
        self.accelerated = accelerate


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
