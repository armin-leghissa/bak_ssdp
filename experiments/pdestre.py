#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 10 20:29:55 2022
Testing and verifying the P-DESTRE dataset.
@author: armin
"""

import env

from data.pdestre import PDESTRE, P5DESTRE, L
from util.visual import plotBBoxes
from util.timing import PTimer, Precision as P


dset = None
rel  = False

def loadData(hdf=False):
    global dset
    global rel
    rel = hdf
    print("loading data...")
    duration = PTimer(precision=P.ms, gpu=False)
    if hdf: dset = P5DESTRE(env.DATA_PDESTRE)
    else: dset = PDESTRE(env.DATA_PDESTRE)
    print(f"Loading data took {duration}.")

def showImage(idx):
    duration = PTimer(precision=P.ms, gpu=False)
    frame, objects = dset[idx]
    print(f"Frame retrieval took {duration}.")
    boxes, classes = objects
    # extrackt column vector, which is genders in this case.
    plotBBoxes(frame, (boxes, classes.T[0]), L.gender, rel)

def main():
    loadData(hdf=True)
    showImage(104872)

if __name__=="__main__":
    main()
