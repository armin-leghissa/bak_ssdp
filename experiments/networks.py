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
    """
    Transform which decodes a 1-hot tensor to a (label, confidence) tuple.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x=F.softmax(x, dim=1)
        c, l = torch.max(x, 1)
        return l, c


class Conv2Fc2I(nn.Module):
    """
    Interface for fashion networks consisting of 2 conv and 2 fc layers.
    """
    def __init__(self):
        super().__init__()

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.view(-1, self.features)
        x = self.fc1(x)
        x = self.fc2(x)
        return x


class Fashion1(Conv2Fc2I):
    """
    Fashion MNIST network.
    For utilized number of channels (8) in the conv layers,
    the chosen kernel sizes and FC configurations turned out to perform best (accuracy and training speed).
    Depending on optimizer, batch size and epochs, achieved 85% - 89% accuracy.
    Maybe more channels and other micro optimisations might lead to better results.
    """
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 3, 3),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(3, 8, 2),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.features = 8*6*6
        self.fc1 = nn.Sequential(
            nn.Linear(self.features, 72),
            nn.ReLU()
        )
        self.fc2 = nn.Linear(72, 10)


class Fashion1D(Fashion1):
    """
    Fashion network with dropout after first fc layer, as that one has by far the most parameters.
    """
    def __init__(self):
        super().__init__()
        self.fc1.append(nn.Dropout(p=0.2))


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
    Manager for training and testing simple classifier networks like MNIST or CIFAR.
    """
    def __init__(self, module=SDD(), params=SDDParams(), dptrain=None, tptrain=None, dpeval=None, tpeval=None):
        trainmod = nn.Sequential()
        evalmod  = nn.Sequential()
        if dptrain: trainmod.append(dptrain)
        trainmod.append(module)
        if dpeval: evalmod.append(dpeval)
        evalmod.append(module)

        # parameters of module, trainmod and evalmod are shared (the .to() call works in-place),
        # so we use module as pointer to our final state_dict
        self.module=module
        self.trainmod = jit.script(trainmod.to(device=params.device, dtype=params.dtype))
        self.evalmod = jit.script(evalmod.to(device=params.device, dtype=params.dtype))

        self.params = params
        self.criterion = nn.CrossEntropyLoss()
        #self.optimizer = torch.optim.SGD(module.parameters(), lr=params.lr)
        self.optimizer = torch.optim.Adam(module.parameters(), lr=params.lr)

        self.tptrain = tptrain
        self.tpeval = tpeval

    def _convert(self, x, y):
        ddev = x.device
        ndev = self.params.device
        if ndev != ddev:
            x = x.to(ndev)
            y = y.to(ndev)
        return x, y

    def train(self, loader):
        self.trainmod.train()
        for data, target in (self._convert(x, y) for x, y in loader):
            if self.tptrain: target=self.tptrain(target)
            predictions = self.trainmod(data)
            loss = self.criterion(predictions, target)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
        return loss

    def test(self, loader):
        self.evalmod.eval()
        nbatches = len(loader)
        size = len(loader.dataset)
        loss, accuracy = 0, 0
        with torch.no_grad():
            for data, target in (self._convert(x, y) for x, y in loader):
                if self.tpeval: target=self.tpeval(target)
                predictions = self.evalmod(data)
                loss += self.criterion(predictions, target)
                accuracy += (predictions.argmax(1) == target).type(torch.float).sum()
        return (loss/nbatches), (accuracy/size)

    def createLoaders(self, trainset, testset, bstest=200):
        w = os.cpu_count()
        ldtrain = DataLoader(trainset, batch_size=self.params.bs, pin_memory=True, num_workers=w)
        ldtest  = DataLoader(testset, batch_size=bstest, pin_memory=True, num_workers=w)
        return ldtrain, ldtest

    def trainAndTestStat(self, trainset, testset):
        ep = self.params.epochs
        losses = []
        accuracies = []
        ldtrain, ldtest = self.createLoaders(trainset, testset)
        for i in range(1, ep+1):
            print(f"Epoch {i:>4}:")
            loss = self.train(ldtrain).item()
            print(f"     Train loss: {loss:>7f}")
            losses.append(loss)
            _, accuracy = self.test(ldtest)
            accuracy = accuracy.item()
            print(f"  Test Accuracy: {(100*accuracy):>0.1f}%")
            accuracies.append(accuracy)
        return list(range(1, ep+1)), losses, accuracies

    def trainAndTest(self, trainset, testset):
        ep = self.params.epochs
        ldtrain, ldtest = self.createLoaders(trainset, testset)
        for i in range(ep): self.train(ldtrain)
        _, accuracy = self.test(ldtest)
        print(f"Test Accuracy: {(100*accuracy.item()):>0.1f}%")

    def save(self, path):
        torch.save(self.module.state_dict(), path)
        print(f"Model saved to: '{path}'")
