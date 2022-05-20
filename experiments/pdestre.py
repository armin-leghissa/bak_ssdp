#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 10 20:29:55 2022
Testing and verifying the P-DESTRE dataset.
@author: armin
"""

import env

from data.pdestre import PDESTRE, P5DESTRE, L
from modules.transforms import SSDDataPreprocess
from util.visual import plotBBoxes, plotImage
from util.timing import PTimer, Precision as P


dset = None
rel  = False

def loadData(testing=False, hdf=True):
    global dset
    global rel
    rel = hdf
    if testing: transform = SSDDataPreprocess()
    else: transform = None

    print("loading data...")
    duration = PTimer(precision=P.ms, gpu=False)
    if hdf: dset = P5DESTRE(env.DATA_PDESTRE, transform=transform)
    else: dset = PDESTRE(env.DATA_PDESTRE, transform=transform)
    print(f"Loading data took {duration}.")

def showImage(idx):
    duration = PTimer(precision=P.ms, gpu=False)
    f, b, c = dset[idx]
    print(f"Frame retrieval took {duration}.")
    plotImage(f)

def showBoxes(idx):
    duration = PTimer(precision=P.ms, gpu=False)
    f, b, c = dset[idx]
    print(f"Frame retrieval took {duration}.")
    # extract column vector, which is genders in this case.
    plotBBoxes(f, b, c.T[0], labels=L.gender, relative=rel)

def main():
    loadData(testing=True, hdf=True)
    #showBoxes(88)
    showImage(88)

if __name__=="__main__":
    main()
