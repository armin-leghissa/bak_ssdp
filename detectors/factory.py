"""
Created on Sat Sep 10 15:30:14 2022
@author: armin

Factory utilities for constructing several basic SSD model variants for transfer learning.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env
from modules.networks import SSD301, Learning
from data.pdestre import L

import torch
from pathlib import Path
from typing import Iterable


class SSDFactory:
    """
    Factory class for constructing several basic SSD model variants for transfer learning.
    It has to be initialized by the original (optimized) SSD301 model (see ssd2ssd1.py).
    After initialization, the desired variants can be generated.
    """

    def __init__(self, ssdModelPath:Path=env.SSD301):
        # load original ssd301
        self.model301 = torch.load(ssdModelPath)

    def _loadSSD(self):
        ssd301 = SSD301()
        ssd301.load_state_dict(self.model301['model'])
        return ssd301

    def _saveSSD(self, network:SSD301, labels:Iterable[str], path:Path):
        model = {
            'model' : network.state_dict(),
            'labels' : labels,
        }

        torch.save(model, path)

    def _freezeParams(self, module:torch.nn.Module):
        for param in module.parameters():
            param.requires_grad = False

    def create4TrainHeadsOnly(self, attribute:str, path:Path=None):
        ssd301 = self._loadSSD()
        labels = L.labels(attribute)
        # nlabels and +1 for implicit background class
        ssd301.nlabels = len(labels)+1
        ssd301._build_regression_layers(learning=Learning.HeadsOnly)
        ssd301._init_weights(learning=Learning.HeadsOnly)

        # freeze feature layers, which we don't want to train.
        self._freezeParams(ssd301.feature_blocks)

        if path: self._saveSSD(ssd301, labels, path)
        return ssd301, labels

    def create4TrainHeadsAndFeatures(self, attribute:str, path:Path=None):
        ssd301 = self._loadSSD()
        labels = L.labels(attribute)
        # nlabels and +1 for implicit background class
        ssd301.nlabels = len(labels)+1
        ssd301._build_additional_layers(learning=Learning.HeadsAndFeatures)
        ssd301._build_regression_layers(learning=Learning.HeadsAndFeatures)
        ssd301._init_weights(learning=Learning.HeadsAndFeatures)

        # freeze backbone layers, which we don't want to train.
        self._freezeParams(ssd301.feature_blocks[0])

        if path: self._saveSSD(ssd301, labels, path)
        return ssd301, labels
