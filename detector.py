#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Aug 19 12:40:57 2021

@author: armin
"""


import torch

utils = torch.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_ssd_processing_utils')


class SSD:
    def __init__(self, precision='fp32', accelerate=True):
        self.precision = precision
        self.accelerated = accelerate

        # configure tensor type
        if accelerate: torch.set_default_tensor_type('torch.cuda.FloatTensor')
        else: torch.set_default_tensor_type('torch.FloatTensor')

        # load model (the NVIDIA-SSD-300) and class labels
        self.classlabels = utils.get_coco_object_dictionary()
        self.model = model = torch.hub.load(
            'NVIDIA/DeepLearningExamples:torchhub',
            'nvidia_ssd',
            model_math=precision
        )

        # configure model
        if accelerate: model.to('cuda')
        else: model.to('cpu')
        model.eval()

    def prepare(self, uris):
        inputs = [utils.prepare_input(uri) for uri in uris]
        tensor = utils.prepare_tensor(inputs, self.precision == 'fp16')
        #if self.accelerated: tensor = tensor.to('cuda')
        #else: tensor = tensor.to('cpu')
        return inputs, tensor

    def classify(self, tensor):
        with torch.no_grad():
            detections = self.model(tensor)
        return detections

    def decode(self, detections, treshold):
        results = utils.decode_results(detections)
        bestresults=[utils.pick_best(res, treshold) for res in results]
        return bestresults

    def process(self, uris, treshold=0.4):
        # prepare (scale to 300x300) input and create tensor from images
        inputs, tensor = self.prepare(uris)

        # running the forward pass:
        detections = self.classify(tensor)

        # decode the results
        results = self.decode(detections, treshold)
        return inputs, results
