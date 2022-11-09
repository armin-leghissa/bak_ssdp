"""
Created on Tue May 10 20:29:55 2022
@author: armin

Testing the PDESTRE dataset.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from data import pdestre as D
from data.pdestre import L, A, M
from modules import transforms as TT
from util.visual import plotBBoxes, plotImage
from util.timing import PTimer, Precision as P


dset = None
rel  = False
fullimg = False
attrib = 0


def loadData(mode=M.Testing, split=0.7, attr=A.accessories, full=False):
    """
    Testing the train/test split of the hdf5 data set version.
    """
    global dset
    global rel
    global fullimg
    global attrib
    rel = True
    fullimg = full
    attrib = attr
    #transform = (None if full else SSDInfDataPreprocess(getlabels=attr, cutout=0.42))
    transform=TT.SSDTrainEvalDataPreprocess(
        getlabels=attr,
        crop=TT.SSDCenterRandCrop(ymean=0.7, smean=315, ssigma=9)
    )

    print("loading data...")
    duration = PTimer(precision=P.ms, gpu=False)
    #dset = D.PDESTREVid(
    dset = D.PDESTREImg(
        env.DATA_PDESTRE,
        size='1536',
        mode=mode,
        split=split,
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
    if fullimg: c = c[:,attrib]
    print(f"Frame retrieval took {duration}.")
    plotBBoxes(f, b, c, labels=L.labels(attrib), relative=rel)

def showAllBoxes(step=75):
    i = 0
    s = len(dset)
    while i < s:
        showBoxes(i)
        i+=step

def main(attr, full):
    loadData(attr=attr, full=full)
    showBoxes(4786)

if __name__=="__main__":
    main(attr=A.accessories, full=False)
