#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Mar 24 19:49:35 2022

@author: armin
"""

from util.visual import ensureImage

from matplotlib import pyplot as plot


def imgprintn(images, titles=None):
    fig, ax = plot.subplots(1, len(images))
    for i, img in enumerate(images):
        ax[i].imshow(ensureImage(img))
        if titles: ax[i].set_title(titles[i])

    plot.show()
