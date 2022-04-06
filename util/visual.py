#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Utilities for visual tasks like plotting and visualisation.

Created on Tue Apr  5 18:39:06 2022
@author: armin
"""

import torch
from torchvision import transforms as T
from matplotlib import pyplot as plot


tensor2Img = T.ToPILImage()


def ensureImage(img):
    # if we have a single tensor img with 3 channels, we must convert it first
    if isinstance(img, torch.Tensor):
        img = img.detach()
        shape = img.shape
        if len(shape) == 3: # RGB 3 channel image
            if shape[0] == 3:
                img = tensor2Img(img)
            elif shape[0] == 1: # pseuedo 2D image
                img = img.squeeze()

    # graymap tensor images can be printed directly
    return img


def imgprint(img, label, conf=1.0, cmap=None):
    img = ensureImage(img)
    fig, ax = plot.subplots()
    ax.set_title(f"{label}  ({round(conf*100)}%)")
    plot.imshow(img)
    if cmap: plot.set_cmap(cmap)
    plot.show()
