#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 19 12:40:57 2021

@author: armin
"""

from detectors.base import Detector

import torch

utils = torch.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_ssd_processing_utils')


class SSD(Detector):
    """
    Simple detector example using the torchhub resources.
    Because we don't have acces to the internals of the components, control is rather limited.
    """

    classlabels = None

    def __init__(self, precision='fp32', accelerated=True):
        super().__init__(precision, accelerated)

        # load model (the NVIDIA-SSD-300) and class labels
        if not SSD.classlabels: SSD.classlabels = utils.get_coco_object_dictionary()

        self.model = model = torch.hub.load(
            'NVIDIA/DeepLearningExamples:torchhub',
            'nvidia_ssd',
            model_math=precision
        )

        # configure model
        if accelerated: model.to('cuda')
        else: model.to('cpu')
        model.eval()

    def labels(self):
        return SSD.classlabels

    def prepare(self, uris):
        inputs = [utils.prepare_input(uri) for uri in uris]
        tensor = utils.prepare_tensor(inputs, self.precision == 'fp16')

        # because of limited control, prepare_tensor already delivers gpu tensors,
        # which we have to swithch appropriately, which in turn leads to a copy.
        if self.accelerated: tensor = tensor.to('cuda')
        else: tensor = tensor.to('cpu')
        return inputs, tensor

    def classify(self, tensor):
        with torch.no_grad():
            detections = self.model(tensor)
        return detections

    def decode(self, detections, treshold):
        results = utils.decode_results(detections)
        bestresults=[utils.pick_best(res, treshold) for res in results]
        return bestresults
