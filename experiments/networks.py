#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Mar 22 22:20:23 2022

@author: armin
"""

import os

import torch
from torch import nn, jit
from torch.functional import F
from torch.utils.data import DataLoader

class TConvert(nn.Module):
    def __init__(self, dtype=torch.float, device=torch.device('cpu')):
        super().__init__()
        self.dtype=dtype
        self.device=device
    def forward(self, x):
        if isinstance(x, torch.Tensor):
            if self.dtype == x.dtype and self.device == x.device:
                return x
            else:
                return x.to(dtype=self.dtype, device=self.device)
        else:
            return torch.tensor(x, dtype=self.dtype, device=self.device)


class TDecode(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(self, x):
        # TODO this does not what we want.
        x=F.softmax(x, dim=1)
        c, l = torch.max(x, 1)
        return l, c


class SDD(nn.Module):
    """
    The SimpleDigitDetector.
    Simple linear 2-Layer network for mnist character tetection.
    It takes 28*28 = 784 sw pixels as input and returns a vector of size 10 for 10 digits.
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            nn.Linear(784, 512),
            nn.ReLU(),
            nn.Linear(512, 10),
        )

    def forward(self, x):
        # make vec784 from mat28x28
        x = self.flatten(x)
        # apply our layers to the flattened input
        x = self.layers(x)
        return x


class SDD2(nn.Module):
    """
    The SimpleDigitDetector.
    Simple linear 3-Layer network for mnist character tetection.
    It takes 28*28 = 784 sw pixels as input and returns a vector of size 10 for 10 digits.
    """

    def __init__(self):
        super().__init__()
        self.flatten = nn.Flatten()
        self.layers = nn.Sequential(
            nn.Linear(784, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        # make vec784 from mat28x28
        x = self.flatten(x)
        # apply our layers to the flattened input
        x = self.layers(x)
        return x


class SDDDetector():
    def __init__(self, modelfile, net=SDD(), preprocess=TConvert(device=torch.device('cuda')), postprocess=TDecode()):
        # load model
        model = torch.load(modelfile)
        net.load_state_dict(model)

        # create processor
        process = nn.Sequential()
        if preprocess: process.append(preprocess)
        process.append(net)
        if postprocess: process.append(postprocess)

        # modes and jit optimize
        process.cuda()
        process.eval()
        self.process = jit.script(process)

    def run(self, x):
        with torch.no_grad(): labels, confs = self.process(x)
        return zip(labels.tolist(), confs.tolist())


class SDDParams():
    """
    Training parameters for the SimpleDigitDetector
    """
    def __init__(self, lr=1e-3, bs=64, epochs=6):
        self.lr=lr
        self.bs=bs
        self.epochs=epochs
        self.dtype=torch.float
        self.device=torch.device('cuda')


class SDDManager():
    """
    Manager for SimpleDigitDetector network.
    """

    def __init__(self, module=SDD(), params=SDDParams(), transform=None, ttransform=None):
        self.module = module.to(device=params.device, dtype=params.dtype)
        self.params = params
        self.loss = nn.CrossEntropyLoss()
        self.optimizer = torch.optim.SGD(module.parameters(), lr=params.lr)
        self.transform = transform
        self.ttransform = ttransform

    def _convert(self, x, y):
        ddev = x.device
        ndev = self.params.device
        if ndev != ddev:
            x = x.to(ndev)
            y = y.to(ndev)
        return x, y

    def train(self, loader):
        for xb, yb in (self._convert(x, y) for x, y in loader):
            if self.transform: xb=self.transform(xb)
            if self.ttransform: yb=self.ttransform(yb)
            predictions = self.module(xb)
            loss = self.loss(predictions, yb)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        loss = loss.item()
        print(f"Train loss: {loss:>7f}")
        return loss

    def test(self, loader):
        nbatches = len(loader)
        size = len(loader.dataset)
        loss, ncorrect = 0, 0
        with torch.no_grad():
            for xb, yb in (self._convert(x, y) for x, y in loader):
                predictions = self.module(xb)
                loss += self.loss(predictions, yb).item()
                ncorrect += (predictions.argmax(1) == yb).type(torch.float).sum().item()

        loss /= nbatches
        ncorrect /= size
        print(f"  Accuracy: {(100*ncorrect):>0.1f}%, Avg loss: {loss:>8f} \n")
        return ncorrect

    def trainAndTestStat(self, trainset, testset):
        bs = self.params.bs
        ep = self.params.epochs
        losses = []
        accuracies = []
        w = os.cpu_count()
        ldtrain = DataLoader(trainset, batch_size=bs, pin_memory=True, num_workers=w)
        ldtest  = DataLoader(testset, batch_size=bs, pin_memory=True, num_workers=w)
        for i in range(ep):
            losses.append(self.train(ldtrain))
            accuracies.append(self.test(ldtest))

        return list(range(1, ep+1)), losses, accuracies

    def trainAndTest(self, trainset, testset):
        bs = self.params.bs
        ep = self.params.epochs
        w = os.cpu_count()
        ldtrain = DataLoader(trainset, batch_size=bs, pin_memory=True, num_workers=w)
        ldtest  = DataLoader(testset, batch_size=bs, pin_memory=True, num_workers=w)
        for i in range(ep): self.train(ldtrain)
        self.test(ldtest)

    def save(self, path):
        torch.save(self.module.state_dict(), path)
        print(f"module saved to: '{path}'")
