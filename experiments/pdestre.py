#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 10 20:29:55 2022
Testing and verifying the P-DESTRE dataset.
@author: armin
"""

import env

from data.pdestre import PDESTRE, L
from util.visual import plotBBoxes


data = PDESTRE(env.DATA_PDESTRE)


def showImage(idx):
    frame, objects = data[idx]
    boxes, classes = objects
    # extrackt column vector, which is genders in this case.
    plotBBoxes(frame, (boxes, classes.T[2]), L.body)
