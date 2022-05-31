"""
Created on Sun May 22 16:44:36 2022
@author: armin

This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env

from detectors import defaultboxes
from detectors import config

from modules.networks import ResNet, SSD300
from modules import decoding as D

import torch
from torch import nn, jit
from torchvision import transforms as T


class SSDDetector():
    """
    New nn.Module based detector (inference only) for SSD/SSDP.
    This simply glues preprocess, SSD network and decoding/postprocessing together and performs optimization.
    """
    def __init__(
            self,
            preprocess=T.Normalize(mean=(.5,.5,.5), std=(.5,.5,.5)),
            postprocess=None,
            modelfile=env.SSD300_ORIGINAL,
            optimized=False
        ):
        self.optimized=optimized
        network = SSD300(backbone=ResNet("resnet50"))

        # load model
        model = torch.load(modelfile)
        network.load_state_dict(model['model'])
        labels = model['label_map']
        del labels[0] # we don't need the 'background' label for classifying.
        self.labels = tuple(labels.values())

        # create processor pipeline
        process = nn.Sequential()
        if preprocess: process.append(preprocess)
        process.append(network)
        if postprocess is None:
            process.append(D.BBoxDecode(defaultboxes.xywh(**config.SSD300_Coco)))
            process.append(D.FilterNMS2(iou_treshold=0.45))
            process.append(D.PostProcess(minprob=0.2))
        else:
            for p in postprocess:
                process.append(p)
        if postprocess: process.append(postprocess)

        # move to gpu, put to eval mode
        process.cuda()
        process.eval()

        # perform jit compiling and inference specific optimizations
        if optimized:
            process = jit.script(process)
            self.process = jit.optimize_for_inference(process)
        else:
            self.process = process

    def run(self, x):
        """
        Execute detector on given input.

        Parameters
        ----------
        x : torch.Tensor
            single image or batch of images.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
            predicted boxes, labels, scores [batchidx], depending on postprocessing.
        """
        with torch.no_grad():
            return self.process(x)
