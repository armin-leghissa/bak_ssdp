"""
Created on Sun May 22 16:44:36 2022
@author: armin

This module contains classes for detection, training and evaluation of ssd network architectures.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env
import constants as C

from detectors import defaultboxes, config
from detectors.factory import SSDFactory

from modules import networks as N
from modules import decoding as D
from modules import encoding as E
from modules import transforms as TT
from modules import loss as L
from modules import containers as CC
from util.timing import Timer

from collections import namedtuple as NTuple
#import os

import torch
from torch import nn, jit
from torch.utils.data import DataLoader
from torch.optim.adam import Adam
#from torch.optim.sgd import SGD
from torchvision import transforms as T


class SSDDetector():
    """
    New nn.Module based detector (inference only) for SSD/SSDP.
    This simply glues preprocess, SSD network and decoding/postprocessing together and performs optimization.
    NOTE: the detector relies on the unified model format, see /tools/ssdUnify.py
    """
    def __init__(
            self,
            preprocess=T.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD),
            postprocess=None,
            modelfile=env.SSD300,
            network=N.SSD300(),
            optimized=True
        ):
        self.optimized=optimized

        # load model
        model = torch.load(modelfile)
        network.load_state_dict(model['model'])
        # we don't need the 'background' label for classifying.
        self.labels = model['labels'][1:]

        # create processor pipeline
        process = nn.Sequential()
        if preprocess: process.append(preprocess)
        process.append(network)
        if postprocess is None:
            process.append(D.BBoxDecode(defaultboxes.xywh(**config.SSD300_PDESTRE)))
            process.append(D.FilterNMS2(iou_treshold=0.5))
            process.append(D.PostProcess(topk=64, minprob=0.3))
        else:
            for p in postprocess:
                process.append(p)
        if postprocess: process.append(postprocess)

        # move to gpu, put to eval mode
        process.cuda()
        process.eval()

        # perform jit compiling and inference specific optimizations
        if optimized:
            process = jit.script(process)
            self.process = jit.optimize_for_inference(process)
        else:
            self.process = process

    def run(self, x):
        """
        Execute detector on given input.

        Parameters
        ----------
        x : torch.Tensor
            single image or batch of images.

        Returns
        -------
        Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]
            predicted boxes, labels, scores [batchidx], depending on postprocessing.
        """
        with torch.no_grad():
            return self.process(x)


Parameters = NTuple(
    typename='Parameters',
    field_names=[
        # hyperparameters
        'epochs',
        'batchsize',
        'learningrate',
        'momentum',
        'weightdecay',

        # training parameters
        'snapshotname',
        'attribute',
        'headsonly',
        'decayonlyweights'
    ]
)


class SSDTrainer:
    def __init__(self, basepath, trainset, testset, optimize=True):
        self.factory  = SSDFactory()
        self.network  = None
        self.labels   = None
        self.parameters:Parameters = None
        self.duration = "00:00"

        self.basepath = basepath
        self.trainset = trainset
        self.testset  = testset
        self.optimize = optimize

    def _init_network(self):
        p = self.parameters
        if p.headsonly:
            self.network, self.labels = self.factory.create4TrainHeadsOnly(p.attribute)
        else:
            self.network, self.labels = self.factory.create4TrainHeadsAndFeatures(p.attribute)

    def _init_pipelines(self):
        # create pipelines
        priors = defaultboxes.ltrb(**config.SSD300_PDESTRE)
        trainpipeline = CC.SSDPipeline(
            TT.SSDTrainPP(),
            E.SSDEncoding0(priors),
            self.network,
            L.SSDLoss()
        )
        evalpipeline = CC.SSDPipeline(
            TT.SSDEvalPP(),
            E.SSDEncoding0(priors),
            self.network,
            L.SSDLoss()
        )

        # optimizing where applicable
        trainpipeline.cuda().train()
        evalpipeline.cuda().eval()

        if self.optimize:
            self.trainpipeline = jit.script(trainpipeline)
            evalpipeline = jit.script(evalpipeline)
            self.evalpipeline = jit.optimize_for_inference(evalpipeline)
        else:
            self.trainpipeline = trainpipeline
            self.evalpipeline = evalpipeline

    def _init_optimizer(self, decayonlyweights:bool):
        if decayonlyweights:
            # ten cent trick: taken from original project
            decay, no_decay = [], []
            for name, param in self.network.named_parameters():
                if not param.requires_grad:
                    continue  # frozen weights
                if len(param.shape) == 1 or name.endswith(".bias"):
                    no_decay.append(param)
                else:
                    decay.append(param)
            mparams = [{'params': no_decay, 'weight_decay': 0.0}, {'params': decay}]
        else:
            mparams = self.network.parameters()

        p = self.parameters
        # lr calculation also taken from original project:
        #lr = p.learningrate * (p.batchsize / 32)
        self.optimizer = Adam(mparams, lr=p.learningrate,  weight_decay=p.weightdecay)
        #self.optimizer = SGD(mparams, lr=lr,  weight_decay=p.weightdecay, momentum=p.momentum)

    def _init_loaders(self):
        w = 2 #os.cpu_count()
        bstrain = self.parameters.batchsize
        bstest  = 2*bstrain
        self.trainloader = DataLoader(self.trainset, batch_size=bstrain, pin_memory=True, num_workers=w, shuffle=True)
        self.testloader  = DataLoader(self.testset, batch_size=bstest, pin_memory=True, num_workers=w, shuffle=False)

    def _test(self):
        data = iter(self.testloader)
        loss = 0
        i = 0
        duration = Timer(millis=False)

        while True:
            try:
                i += 1
                fbc = next(data)
                loss += self.evalpipeline(fbc)
            except StopIteration as si:
                # make iteration stop visible if not due to regular end
                if si.args: print(f"\tEnded test run: {si}")
                break

        return (loss/i).cpu(), duration

    def _train_epoch(self, iteration):
        duration = Timer(millis=False)
        tlosses = []
        elosses = []
        data = iter(self.trainloader)

        # iterations for train and evaluation loss
        nt = 50 #10*(32/self.parameters.batchsize)
        ne = 500

        while True:
            try:
                fbc = next(data)
                loss = self.trainpipeline(fbc)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # only print status all nt batches
                if iteration % nt == 0:
                    tl = loss.detach().cpu()
                    print(f"\tBatch {iteration:>6}:\tduration: {duration}, tloss: {tl.item():.02f}")
                    tlosses.append(tl)

                # only test all ne batches to shorten training time
                if iteration % ne == 0:
                    el, ed = self._test()
                    print(f"\t\t\t\t\tduration: {ed}, eloss: {el.item():.02f}")
                    elosses.append(el)

                iteration += 1

            except StopIteration as si:
                # make iteration stop visible if not due to regular end
                if si.args: print(f"\tEnded epoch: {si}")
                break

        return tlosses, elosses, iteration

    def train(self, parameters:Parameters):
        self.parameters = p = parameters
        self._init_loaders()
        self._init_network()
        self._init_pipelines()
        self._init_optimizer(decayonlyweights=p.decayonlyweights)

        iteration = 0
        tlosses = []
        elosses = []
        duration = Timer(millis=False)
        duration_complete = Timer(millis=False)

        batches = len(self.trainloader)
        images = len(self.trainloader.dataset)
        print(f"Start Training: {batches}@{p.batchsize} batches ({images} images), {p.epochs} epochs:")
        duration_complete.begin()

        for epoch in range(0, p.epochs):
            duration.begin()
            tl, el, iteration = self._train_epoch(iteration)
            print(f"Epoch {epoch:>6}: duration: {duration}, loss: {tl[-1]:.02f}")
            tlosses.extend(tl)
            elosses.extend(el)

        self.duration = str(duration_complete)
        self.save()
        return torch.tensor(tlosses), torch.tensor(elosses)

    def save(self):
        model = {
            'model': self.network.state_dict(),
            'labels': self.labels
        }
        name = f"{self.basepath.stem}_{self.parameters.snapshotname}"
        modelpath = self.basepath.with_stem(name)
        torch.save(model, modelpath)
