#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 16 16:46:22 2021

@author: armin
"""

from detectorsorig.base import Detector
from modules.networks import SSD300, ResNet
from original.src.utils import dboxes300_coco, Encoder
from original.dle.inference import prepare_input

import env
import torch
import numpy as np

#from apex.fp16_utils import network_to_half


class DetectorSSD(Detector):
    """
    Customized SSD detector which allows complete control over the internals of the SSD building blocks.
    Weights as well as class labels (80) are loaded from the model file, a so-called state dict.
    """

    classlabels = None


    def __init__(self, modelfile=env.SSD300_ORIGINAL, precision='fp32', accelerated=True):
        super().__init__(precision, accelerated)
        self.ssd300 = SSD300(backbone=ResNet("resnet50"))

        # load weights and labels from model file .
        # it is simply a state-dict, which stores weights, biases (tensors) for the cnn layers,
        # as well as labels and other stuff
        model = torch.load(modelfile)
        self.ssd300.load_state_dict(model['model'])

        # fetch labels from model, except the 'background' label:
        if not DetectorSSD.classlabels:
            labels = model['label_map']
            del labels[0] # we don't need the 'background' label for classifying.
            DetectorSSD.classlabels = list(labels.values())

        # set device: cpu/gpu and precision accordingly.
        # all model-operations work in-place.
        if accelerated: self.ssd300.cuda()
        if precision != "fp32":
            #self.ssd300 = network_to_half(self.ssd300)
            self.ssd300.half()
            self._batchnorm_to_float(self.ssd300)

        # set model to classify mode
        self.ssd300.eval()


    def labels(self):
        return DetectorSSD.classlabels;


    def prepare(self, uris):
        # load images
        inputs = [prepare_input(uri) for uri in uris]
        # NHWC and NCHW are data formats optimized for computing.
        NHWC = np.array(inputs)
        NCHW = np.swapaxes(np.swapaxes(NHWC, 2, 3), 1, 2)

        # create tensor, living on gpu or cpu, accordingly.
        # TODO does the order of the following operations matter?
        tensor = torch.from_numpy(NCHW).float()
        tensor = tensor.contiguous() # what is this for?? test this later.
        if self.accelerated: tensor = tensor.cuda()
        if self.precision != "fp32": tensor = tensor.half()
        return inputs, tensor


    def classify(self, tensor):
        with torch.no_grad(): return self.ssd300(tensor)


    def filterresult(self, results, treshold):
        bboxes, classes, confidences = results
        best = np.argwhere(confidences > treshold).squeeze(axis=1)
        # best = np.argwhere(confidences > threshold)[:, 0]
        return [pred[best] for pred in results]


    def decode(self, detections, treshold=0.4):
        # create default boxes (this proces does not need to run on gpu??)
        # TODO can the encoder and default boxes be reused??
        dboxes = dboxes300_coco()
        encoder = Encoder(dboxes)

        # "decode" the result - what exactly does that mean? what is "criteria=0.5"?
        ploc, plabel = [val.float() for val in detections]
        results = encoder.decode_batch(ploc, plabel, criteria=0.5, max_output=20)
        results = [[pred.detach().cpu().numpy() for pred in predictions] for predictions in results]

        # filter the results with highest confidences
        return [self.filterresult(detections, treshold) for detections in results]
