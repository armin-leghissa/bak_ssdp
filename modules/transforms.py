#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Torch modules for performing transformations.
Created on Mon Apr 25 23:28:19 2022

@author: armin
"""


from typing import Optional

import torch
from torch import nn, Tensor
from torchvision import transforms as T
from torchvision.transforms import functional as F


class GaussianNoise(nn.Module):
    """
    Augmentation transformation which applies gaussian noise on given tensor.
    Application is conventional (alpha) blending, where factor=0 means no noise and factor=1 means noise only.
    """
    def __init__(self, factor=0.1):
        """
        Creates transform providing a noise factor.

        Parameters
        ----------
        factor : float, optional
            Value in range [0.0, 1.0]. The default is 0.1.
        """
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x*(1-self.factor) + torch.rand_like(x) * self.factor

    def __repr__(self):
        return  f'{self.__class__.__name__}(factor={self.factor})'


class BottomCenterCrop(nn.Module):
    """
    Cropss a quadratic part at the bottom center of the original image.
    In most pedestrian images, at the top is just sky and therefore there's no pedestrian.
    """
    def __init__(self, part=0.8):
        """
        Parameters
        ----------
        part : float, optional
            Height percentage of the original image. The default is 0.8.
        """
        super().__init__()
        self.part = part

    def forward(self, x):
        h, w = x.shape[-2:]
        s = int(self.part * h)
        l=(w-s)//2
        t=h-s
        x = F.crop(x, t, l, s, s)
        return x


class SSDDataPreprocess(nn.Module):
    """
    Dataset preprocess for SSD.
    Performs the minimum required transforms crop and resize.
    This must happen on CPU because we need equal image sizes for batch sampling,
    which seems not possible on GPU.
    """
    def __init__(self, size=(300,300)):
        super().__init__()
        self.crop = BottomCenterCrop()
        self.resize = T.Resize(size, antialias=True)

    def forward(self, frame, boxes: Optional[Tensor]=None, classes: Optional[Tensor] = None):
        frame = self.crop(frame)
        frame = self.resize(frame)
        return frame, boxes, classes
