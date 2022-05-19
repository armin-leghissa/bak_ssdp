#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 22 19:09:34 2022

@author: armin
"""

import env

from experiments.networks import SDDManager, SDDParams, SDDDetector, TConvert, SDD2
from util.visual import plotImage, plotTrainStats
from util.timing import PTimer, Precision
from data.simple import FolderSet2 as FolderSet

import torch

from torch import nn, jit

from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T

from time import perf_counter_ns as time


# scriptable transform for augmentation
# normalization for grayscale:
# T.Normalize((0.5, ), (0.5, ))
trainTrans = nn.Sequential(
    T.RandomPerspective(0.15),
    T.RandomRotation((-6, 2)),
    T.RandomResizedCrop(28, ratio=(1.1, 1.1), scale=(0.9, 1.0)),
    T.RandomInvert(),
    T.ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5),
)

evalTrans = nn.Sequential(
    TConvert(device=torch.device('cuda')),
    T.Grayscale(1),
)

ldTrans = T.Compose([
    T.Resize([28,], antialias=True),
    T.CenterCrop(28),
])

ttrans = TConvert(dtype=torch.uint8)

# load mnist data sets, training and testing for character regognition
dtrain = datasets.MNIST(
    root=env.DATA_MNIST,
    train=True,
    download=True,
    transform=T.ToTensor(),
    target_transform=ttrans,
)
dtest = datasets.MNIST(
    root=env.DATA_MNIST,
    train=False,
    download=True,
    transform=T.ToTensor(),
    target_transform=ttrans,
)

customdata = FolderSet(env.DATA_NUMBERS, transform=ldTrans)

# train and save the model
#params = SDDParams(bs=20, epochs=12)    # 88.7%; 12.9s
#params = SDDParams(bs=30, epochs=12)    # 86.6%; 8.2s ++
params = SDDParams(bs=30, epochs=20)     # 87%;   8.9s ++
#params = SDDParams(bs=92, epochs=60)   # 81%;   6.7s
#params = SDDParams(bs=200, epochs=50)   # 78.1%; 8.8s
managera = SDDManager(module=SDD2(), transform=jit.script(trainTrans), params=params)

# use the detector
detector1 = SDDDetector(env.SDD_AUGMENT2, net=SDD2())
detector2 = SDDDetector(env.SDD_AUGMENT2, net=SDD2(), preprocess=evalTrans)
loader1  = DataLoader(dtest, batch_size=4, pin_memory=True, shuffle=True, num_workers=8)
loader2 = DataLoader(customdata, batch_size=4, pin_memory=True, shuffle=True, num_workers=8)


def trainNetwork():
    print("training with augmentation")
    t = time()
    managera.trainAndTest(dtrain, dtest)
    torch.cuda.synchronize()
    t = (time()-t)/1e9
    print(f"Elapsed time: {round(t, 3)}s.")
    managera.save(env.SDD_AUGMENT2)


def trainWithStatistics(save=False):
    duration = PTimer(precision=Precision.s)
    xs, losses, accuracies = managera.trainAndTestStat(dtrain, dtest)
    print(f"Elapsed time: {duration}.")
    plotTrainStats(xs, [(losses, accuracies)], title="Training Loss")
    if save: managera.save(env.SDD_AUGMENT2)


def detectImages(detector=detector1, loader=loader1):
    t0 = time()
    batch, _ = next(iter(loader))
    t1=time()
    print(f"Loaded batch: {round((t1-t0)/1e6, 3)}ms.")
    t1=time()
    results = detector.run(batch)
    torch.cuda.synchronize()
    t2 = time()
    print(f"Classified batch: {round((t2-t1)/1e6, 3)}ms.")
    for i, result in enumerate(results):
        print(result)
        l, c = result
        img = batch[i]
        plotImage(img, l, c)


def imageAndLabel(idx, data=dtrain):
    img, label = data[idx]
    return img.squeeze(), label


def printImage(idx):
    i, l = dtrain[idx]
    i = trainTrans(i)
    plotImage(i, l)
