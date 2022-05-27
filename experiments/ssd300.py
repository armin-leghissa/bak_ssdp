"""
Created on Mon May 23 21:10:18 2022
@author: armin

This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from detectors.ssd import SSDDetector
from data.simple import FolderSet2
from modules import transforms as TT
from util.visual import plotImage

from torch import nn, device
from torchvision import transforms as T


datapp = nn.Sequential(
    TT.FloatImage(device=device('cuda')),
    T.Resize([300,], antialias=True),
    T.CenterCrop(300),
)

detector = SSDDetector(optimized=False)
data = FolderSet2(env.DATA_2TEST, transform=datapp)


def run(i):
    im, _ = data[i]
    print(im.type())
    print(im.shape)
    plotImage(im)
    ploc, plabel = detector.run(im)

    print("type and shape of the output tensors\n----------------------------")
    print(ploc.type(), plabel.type())
    print(ploc.shape, plabel.shape)

    # this is for printing the raw output of ssd300
    # print("\ndata samples boxes:")
    # print(ploc[0,:,:5])
    # print("\ndata samples scores")
    # print(plabel[0,:,:5])

    # this is for printing the output of scale step
    print("\ndata samples boxes:")
    print(ploc[0,:5,:])
    print("\ndata samples probs")
    print(plabel[0,:5,:])


def main():
    run(2)

if __name__=="__main__":
    main()
