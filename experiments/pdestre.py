"""
Created on Tue May 10 20:29:55 2022
@author: armin

Testing the PDESTRE dataset.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from data.pdestre import PDESTREVid, L, A
from modules.transforms import SSDInfDataPreprocess
from util.visual import plotBBoxes, plotImage
from util.timing import PTimer, Precision as P


dset = None
rel  = False


def loadData(testing=True, training=False):
    """
    Testing the train/test split of the hdf5 data set version.
    """
    global dset
    global rel
    rel = True
    transform = SSDInfDataPreprocess(getlabels=A.accessories, cutout=0.8)

    print("loading data...")
    duration = PTimer(precision=P.ms, gpu=False)
    dset = PDESTREVid(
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
    plotBBoxes(f, b, c, labels=L.accessories, relative=rel)

def main():
    loadData(testing=True, training=False)
    showBoxes(88)
    #showImage(88)

if __name__=="__main__":
    main()
