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
from util.timing import PTimer, Timer, Precision as P


dset = None

def loadData(hdf=False):
    global dset
    duration = Timer()
    if hdf: pass
    else: dset = PDESTRE(env.DATA_PDESTRE)
    print(f"duration data: {duration}")

def showImage(idx):
    duration = PTimer(precision=P.ms, gpu=False)
    frame, objects = dset[idx]
    print(f"Frame retrieval took {duration}.")
    boxes, classes = objects
    # extrackt column vector, which is genders in this case.
    plotBBoxes(frame, (boxes, classes.T[2]), L.body)
