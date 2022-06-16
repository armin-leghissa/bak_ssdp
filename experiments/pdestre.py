"""
Created on Tue May 10 20:29:55 2022
@author: armin

This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from data.pdestre import PDESTRE, P5DESTRE, L, A
from modules.transforms import SSDInfDataPreprocess
from util.visual import plotBBoxes, plotImage
from util.timing import PTimer, Precision as P


dset = None
rel  = False

def loadData(testing=False, hdf=True):
    """
    Simple testing of either hdf5 or the csv based pdestre dataset.
    """
    global dset
    global rel
    rel = hdf
    if testing: transform = SSDInfDataPreprocess()
    else: transform = None

    print("loading data...")
    duration = PTimer(precision=P.ms, gpu=False)
    if hdf: dset = P5DESTRE(env.DATA_PDESTRE, transform=transform)
    else: dset = PDESTRE(env.DATA_PDESTRE, transform=transform)
    print(f"Loading data took {duration}.")

def loadData2(testing=True, training=False):
    """
    Testing the train/test split of the hdf5 data set version.
    """
    global dset
    global rel
    rel = True
    transform = SSDInfDataPreprocess()

    print("loading data...")
    duration = PTimer(precision=P.ms, gpu=False)
    dset = P5DESTRE(
        env.DATA_PDESTRE,
        testing=testing,
        training=training,
        transform=transform
    )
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
    # extract column vector of desired attribute values.
    plotBBoxes(f, b, c.T[A.accessories], labels=L.accessories, relative=rel)

def main():
    #loadData(testing=True, hdf=True)
    loadData2(testing=True, training=False)
    showBoxes(88)
    #showImage(88)

if __name__=="__main__":
    main()
