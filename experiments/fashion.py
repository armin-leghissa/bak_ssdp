#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 22 19:09:34 2022

@author: armin
"""

import env

from experiments import networks as en
from util.visual import plotImage, plotTrainStats
from util.timing import PTimer, Precision

import torch

from torch import nn

from statistics import mean, median

#from torch.utils.data import DataLoader
from torchvision import datasets
from torchvision import transforms as T


# scriptable transform for augmentation
# noise transform:
# return tensor + torch.randn(tensor.size()) * self.std + self.mean
trainTrans = nn.Sequential(
    #T.RandomPerspective(0.15),
    #T.RandomRotation((-2, 2)),
    #T.RandomResizedCrop(28, ratio=(1.1, 1.1), scale=(0.9, 1.0)),
    #T.RandomInvert(),
    #T.ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5),
    T.Normalize((0.5, ), (0.5, )),
)

# for mnist images (already grayscale)
evalTrans1 = nn.Sequential(
    en.TConvert(device=torch.device('cuda')),
    T.Normalize((0.5, ), (0.5, )),
)

# for arbitrary images
evalTrans2 = nn.Sequential(
    en.TConvert(device=torch.device('cuda')),
    T.Grayscale(1),
    T.Normalize((0.5, ), (0.5, )),
)

ttrans = en.TConvert(dtype=torch.uint8)

# load mnist data sets, training and testing for character regognition
dtrain = datasets.FashionMNIST(
    root=env.DATA_FashionMNIST,
    train=True,
    download=True,
    transform=T.ToTensor(),
    target_transform=ttrans,
)
dtest = datasets.FashionMNIST(
    root=env.DATA_FashionMNIST,
    train=False,
    download=True,
    transform=T.ToTensor(),
    target_transform=ttrans,
)

labels = [
    "Top",
    "Trouser",
    "Pullover",
    "Dress",
    "Coat",
    "Sandal",
    "Shirt",
    "Sneaker",
    "Bag",
    "Boot"
]


# edge cases
params1 = en.SDDParams(bs=20, epochs=30)
params5 = en.SDDParams(bs=200, epochs=150)

# especial for dropout variant
params2d = en.SDDParams(bs=30, epochs=17)   # +++
params3d = en.SDDParams(bs=64, epochs=85)   # +
params4d = en.SDDParams(bs=92, epochs=100)  # ++

# for non-dropout variant
params2 = en.SDDParams(bs=30, epochs=8)     # +++
params3 = en.SDDParams(bs=64, epochs=60)    # +
params4 = en.SDDParams(bs=92, epochs=80)    # ++


# test best arch with different fc variants
manager1 = en.SDDManager(module=en.Fashion1(), params=params2d)
manager2 = en.SDDManager(module=en.Fashion1D(), params=params2d)
manager3 = en.SDDManager(module=en.Fashion1(), params=params2d, dptrain=trainTrans, dpeval=trainTrans)
manager4 = en.SDDManager(module=en.Fashion1D(), params=params2d, dptrain=trainTrans, dpeval=trainTrans)


def trainNetwork():
    print("training ...")
    duration = PTimer(precision=Precision.s)
    manager4.trainAndTest(dtrain, dtest)
    print(f"Elapsed time: {duration}.")
    manager4.save(env.SDD_FASHION1)


def trainWithStatistics():
    duration = PTimer(precision=Precision.s)
    xs, l1, a1 = manager1.trainAndTestStat(dtrain, dtest)
    t1=round(duration.get())
    print(f"Fashion1: elapsed time: {t1}.\n\n")
    _,  l2, a2 = manager2.trainAndTestStat(dtrain, dtest)
    t2=round(duration.get())
    print(f"Fashion2: elapsed time: {t2}.\n\n")
    _,  l3, a3 = manager3.trainAndTestStat(dtrain, dtest)
    t3=round(duration.get())
    print(f"Fashion3: elapsed time: {t3}.\n\n")
    _,  l4, a4 = manager4.trainAndTestStat(dtrain, dtest)
    t4=round(duration.get())
    print(f"Fashion4: elapsed time: {t3}.\n\n")

    # plot stuff
    p = manager1.params
    ac=lambda x: round(x[-1]*100)
    plotTrainStats(
        xs,
        # [(l2, a2)],
        # [f"FC400 {ac(a2)}%, {t2}s"],
        [(l1, a1), (l2, a2), (l3, a3), (l4, a4)],
        [f"-n-d {ac(a1)}%, {t1}s", f"-n+d {ac(a2)}%, {t2}s", f"+n-d {ac(a3)}%, {t3}s", f"+n+d {ac(a4)}%, {t4}s"],
        title=f"FC400 norm., dropout, bs={p.bs}, epochs={p.epochs}",
    )


def testDetector(detector=en.SDDDetector(env.SDD_FASHION1, net=en.Fashion1D(), preprocess=evalTrans1), warmup=5):
    print("Performing warmup...")
    for i in range(warmup):
        img, _ = dtest[i]
        detector.run(img)

    print("Detector test. Exit by entering 'q'.")
    while True:
        line = input("detector > ")
        if line == "q":
            print("Bye.")
            break
        else:
            idx = int(line)
            print(f"Processing image #{idx}...")
            classifyImage(detector, idx)


def benchmarkDetector(detector=en.SDDDetector(env.SDD_FASHION1, net=en.Fashion1D(), preprocess=evalTrans1), warmup=5):
    # warmup
    for i in range(warmup):
        img, _ = dtest[i]
        detector.run(img)

    # benchmark
    durations = list()
    duration = PTimer(precision=Precision.ms)
    for img, _ in dtest:
        duration.begin()
        detector.run(img)
        durations.append(duration.get())

    # conclusion
    lmean = mean(durations)
    lmedi = median(durations)
    print(f"Detection speed:\n\tmean:   {lmean:.3f}ms\n\tmedian: {lmedi:.3f}ms")


def classifyImage(detector, idx):
    img, typ = dtest[idx]
    duration = PTimer(precision=Precision.ms)
    t, c = detector.process(img)
    print(f"Forward pass took {duration}.")
    plotImage(img, labels[t.item()], c.item())


def classifyBatch(detector, loader):
    duration = PTimer(precision=Precision.ms)
    batch, _ = next(iter(loader))
    print(f"Loaded batch: {duration}.")
    results = detector.run(batch)
    print(f"Classified batch: {duration}.")
    for i, result in enumerate(results):
        print(result)
        l, c = result
        img = batch[i]
        plotImage(img, l, c)
