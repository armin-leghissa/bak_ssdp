#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Mar 23 18:09:55 2022

@author: armin
"""

import env
from data.simple import FolderSet

import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import transforms as T

from time import perf_counter_ns as time
from matplotlib import pyplot as plot
from experiments.utils import imgprintn


tenTransform = nn.Sequential(
    T.Resize([300,], antialias=True),
    T.CenterCrop(300),
    T.ConvertImageDtype(torch.float),
    T.RandomHorizontalFlip(),
    # values for evaluating:
    T.ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5, hue=0.05),
    #T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
)

# jit compiled, torchsrcipt edition of our transform
jitTransform = torch.jit.script(tenTransform)

# create fake data for testing
batch = torch.randint(0, 256, size=(50, 3, 300, 300), dtype=torch.uint8)
print("original data")
print(batch.shape)

dataset = FolderSet(env.DATA_1TEST, ttransform=jitTransform)
loader = DataLoader(dataset, batch_size=2)


def processAndShowBatch(batch, gpu=False):
    res, t = measure(batch, jitTransform, gpu=gpu)
    print(f"converted batch of {len(batch)} images in {t} ms.")
    images = [batch[0], res[0]]
    titles = ['original', 'processed']
    imgprintn(images, titles)


def showFromDataSet(nthbatch=0):
    i = 0
    for batch in loader:
        if i == nthbatch: break
        i += 1

    print(batch.shape)
    print(batch.device)
    imgprintn(batch)


def measure(tensor, transform=tenTransform, gpu=False, mconv=False):
    if mconv:
        t0=time()
        if gpu:
            tensor = tensor.to('cuda')
            torch.cuda.synchronize()
    else:
        if gpu:
            tensor = tensor.to('cuda')
            torch.cuda.synchronize()
        t0=time()

    res = transform(tensor)
    if gpu: torch.cuda.synchronize()
    t1=time()
    return res, ((t1-t0)/1000000)


def nmeasure(batch, transform=tenTransform, n=5, gpu=False, conv=False):
    # warmup
    measure(batch, transform, gpu, conv)
    tvalues = []
    for _ in range(n):
        _, t = measure(batch, transform, gpu, conv)
        tvalues.append(t)

    return sum(tvalues)/n


def generateStats(xvalues, n=5, transform=tenTransform):
    cpu = []
    gpu = []
    for bs in xvalues:
        batch = torch.randint(0, 256, size=(bs, 3, 330, 310), dtype=torch.uint8)
        t = nmeasure(batch, transform, n)
        cpu.append(t)
        t = nmeasure(batch, transform, n, True)
        gpu.append(t)

    return cpu, gpu


def tabularize(array):
    line = ' '.join(f"{n:>7}" for n in array)
    print(line)


def plotStats():
    #xs = [1,5,10,15,20,25,30,50]
    xs = list(range(1, 16))
    cpu, gpu = generateStats(xs, 5, tenTransform)
    cpu1, gpu1 = generateStats(xs, 5, jitTransform)
    fig, ax = plot.subplots()
    plot.plot(xs, cpu, label='cpu')
    plot.plot(xs, cpu1, label='ts+cpu')
    plot.plot(xs, gpu, label='gpu')
    plot.plot(xs, gpu1, label='ts+gpu')
    ax.set_xlabel("batch size (n)")
    ax.set_ylabel("processing time (ms)")
    plot.legend()
    plot.grid()
    plot.show()
    tabularize(xs)
    tabularize(round(x, 2) for x in cpu)
    tabularize(round(x, 2) for x in cpu1)
    tabularize(round(x, 2) for x in gpu)
    tabularize(round(x, 2) for x in gpu1)
