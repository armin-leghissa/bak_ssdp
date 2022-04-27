#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Torch modules for performing transformations.
Created on Mon Apr 25 23:28:19 2022

@author: armin
"""

import torch
from torch import nn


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
