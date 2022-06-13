"""
Created on Mon Jun 13 21:25:56 2022
@author: armin

Functions for convolutional arithmetic according following paper:
https://arxiv.org/abs/1603.07285
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import math


def pool(i, k, s=1):
    """
    Calculate output feature map size for pooling layers.
    Sizes are the side lengths of quadratic feature maps.

    Parameters
    ----------
    i : int
        input feature side length.
    k : int
        kernel size (assumed quadratic kernels, k is side length).
    s : int, optional
        stride. The default is 1.

    Returns
    -------
    int
        Output feature side length.
    """
    x=(i-k)/max(1, s)
    return math.floor(x)+1


def conv(i, k, s=1, p=0):
    """
    Calculate output feature size for convolution layers.
    Sizes are the side lengths of quadratic feature maps.

    Parameters
    ----------
    i : int
        input feature side length.
    k : int
        kernel size (assumed quadratic kernels, k is side length)..
    s : int, optional
        stride. The default is 1.
    p : int, optional
        padding. The default is 0.

    Returns
    -------
    int
        Output feature side length..
    """
    x=(i+1*max(0,p)-k)/max(1,s)
    return math.floor(x)+1
