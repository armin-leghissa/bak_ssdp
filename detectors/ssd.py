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

#import os
import numpy as np

import torch
from torch import nn, jit
from torch.utils.data import DataLoader
from torch.optim.adam import Adam
from torchvision import transforms as T


# Extractor with processors with (mostly) original parameters,
# working best with original SSD300 detector of 80 classes.
defaultExtractor = dict(
    decode=D.BBoxDecode(defaultboxes.xywh(**config.SSD300_PDESTRE)),
    filter=D.FilterNMS2(),
    postprocess=D.PostProcess(topk=64, minprob=0.25)
)


class SSDDetector():
    """
    New nn.Module based detector (inference only) for SSD/SSDP.
    This simply glues preprocess, SSD network and decoding/postprocessing together and performs optimization.
    NOTE: the detector relies on the unified model format, see /tools/ssdUnify.py
    """
    def __init__(
            self,
            preprocess=T.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD),
            extractor=None,
            modelfile=env.SSD300,
            network=N.SSD300(),
            optimized=(not C.DEBUG)
        ):
        self.optimized = optimized

        # load model
        model = torch.load(modelfile)
        network.load_state_dict(model['model'])
        self.labels = model['labels']

        # create processor pipeline
        process = nn.Sequential()
        if preprocess: process.add_module('preporcess', preprocess)
        process.add_module('network', network)

        # extractor: none -> use default; not empty -> merge with default; empty -> no extractor
        if extractor is None:
            # extractor = CC.Sequential(*defaultExtractor.values())
            # process.add_module('extractor', extractor)
            for v in defaultExtractor.values(): process.append(v)
        elif extractor:
            de = defaultExtractor.copy()
            de.update(extractor)
            # extractor = CC.Sequential(*de.values())
            # process.add_module('extractor', extractor)
            for v in de.values(): process.append(v)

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
            predicted boxes, labels, scores [batchidx], depending on extractor.
        """
        with torch.no_grad():
            return self.process(x)


class Parameters:
    def __init__(self,
            epochs,
            batchsize,
            learningrate,
            weightdecay,
            attribute,
            tmode=N.Learning.Features
        ):
        # hyper parameters
        self.epochs         = epochs
        self.batchsize      = batchsize
        self.learningrate   = learningrate
        self.weightdecay    = weightdecay

        # network construction parameters
        self.attribute      = attribute
        self.tmode          = tmode

    def __str__(self):
        """
        Creates string like: mode_attr_e1-b10-l4m3-w5m4.
        This is used for creating names of models and plots.
        """
        l = Parameters.ff(self.learningrate)
        w = Parameters.ff(self.weightdecay)
        hyper = f"e{self.epochs}-b{self.batchsize:02d}-l{l}-w{w}"
        return f"{self.tmode}_{self.attribute}_{hyper}"

    def __repr__(self):
        l = Parameters.ff(self.learningrate)
        w = Parameters.ff(self.weightdecay)
        m = repr(self.tmode)
        return f"{m}, {self.attribute}, e={self.epochs}, b={self.batchsize}, l={l}, w={w}"

    def ff(num):
        n = np.format_float_scientific(num, exp_digits=1)
        n = n.replace('.e-', 'm')
        n = n.replace('e-', 'm')
        return n


class SSDTrainer:
    def __init__(self, basepath, trainset, testset, granularity=(50, 500), optimized=(not C.DEBUG)):
        self.factory        = SSDFactory()
        self.network        = None
        self.labels         = None
        self.parameters     = None
        self.duration       = "00:00"

        self.basepath       = basepath
        self.trainset       = trainset
        self.testset        = testset
        self.granularity    = granularity
        self.optimized      = optimized

    def _init_network(self):
        p = self.parameters
        match p.tmode:
            case N.Learning.Heads:
                self.network, self.labels = self.factory.create4TrainHeads(p.attribute)
            case N.Learning.Features:
                self.network, self.labels = self.factory.create4TrainFeatures(p.attribute)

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

        if self.optimized:
            self.trainpipeline = jit.script(trainpipeline)
            evalpipeline = jit.script(evalpipeline)
            self.evalpipeline = jit.optimize_for_inference(evalpipeline)
        else:
            self.trainpipeline = trainpipeline
            self.evalpipeline = evalpipeline

    def _init_optimizer(self):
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
        p = self.parameters
        # lr calculation from original project (1 GPU):
        #lr = p.learningrate * (p.batchsize / 32)
        self.optimizer = Adam(mparams, lr=p.learningrate, weight_decay=p.weightdecay)

    def _init_loaders(self):
        w = 2 #os.cpu_count()
        bstrain = self.parameters.batchsize
        bstest  = 2*bstrain
        self.trainloader = DataLoader(self.trainset, batch_size=bstrain, pin_memory=True, num_workers=w)
        self.testloader  = DataLoader(self.testset, batch_size=bstest, pin_memory=True, num_workers=w)

    def _test(self):
        data = iter(self.testloader)
        loss = torch.tensor([], device="cuda")
        i = 0
        duration = Timer(millis=False)

        while True:
            try:
                i += 1
                fbc = next(data)
                loss = torch.cat((loss, self.evalpipeline(fbc).unsqueeze(0)))
            except StopIteration as si:
                # make iteration stop visible if not due to regular end
                if si.args: print(f"\tEnded test run: {si}")
                break

        return loss.median().cpu(), duration

    def _train_epoch(self, iteration):
        duration = Timer(millis=False)
        tlosses = []
        elosses = []
        epoints = []
        data    = iter(self.trainloader)
        batches = len(self.trainloader)

        # iterations for train and evaluation loss
        #10*(32/self.parameters.batchsize)
        nt, ne = self.granularity

        while True:
            try:
                fbc = next(data)
                loss = self.trainpipeline(fbc)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # only print status all nt batches
                it = iteration+1
                if (it % nt == 0) or (it == batches):
                    tl = loss.detach().cpu()
                    print(f"\tBatch {it:>6}:\tduration: {duration}, tloss: {tl.item():.02f}")
                    tlosses.append(tl)

                # only test all ne batches to shorten training time
                if (it % ne == 0) or (it == batches) or (it == 1):
                    el, ed = self._test()
                    print(f"\t\t\t\t\tduration: {ed}, eloss: {el.item():.02f}")
                    elosses.append(el)
                    epoints.append(iteration)

                iteration += 1

            except StopIteration as si:
                # make iteration stop visible if not due to regular end
                if si.args: print(f"\tEnded epoch: {si}")
                break

        return tlosses, elosses, epoints, iteration

    def train(self, parameters:Parameters):
        self.parameters = p = parameters
        self._init_loaders()
        self._init_network()
        self._init_pipelines()
        self._init_optimizer()

        iteration = 0
        tlosses = []
        elosses = []
        epoints = []
        duration = Timer(millis=False)
        duration_complete = Timer(millis=False)

        batches = len(self.trainloader)
        images = len(self.trainloader.dataset)
        print(f"Start Training: {batches}@{p.batchsize} batches ({images} images), {p.epochs} epochs:")
        duration_complete.begin()

        for epoch in range(0, p.epochs):
            duration.begin()
            tl, el, ep, iteration = self._train_epoch(iteration)
            print(f"Epoch {epoch:>6}: duration: {duration}, loss: {tl[-1]:.02f}")
            tlosses.extend(tl)
            elosses.extend(el)
            epoints.extend(ep)

        # finalize and save
        self.duration = str(duration_complete)
        self.save()

        # finally construct plot data
        tlosses = torch.tensor(tlosses).numpy()
        elosses = torch.tensor(elosses).numpy()
        epoints = torch.tensor(epoints).numpy()

        # construct an approximation graph for training losses
        n, = tlosses.shape
        xs = np.array(tuple(range(n)))*self.granularity[0]
        xs[-1] = epoints[-1]
        poly = np.polyfit(xs, tlosses, 5)
        tapprox = np.poly1d(poly)(xs)
        return xs, tlosses, tapprox, epoints, elosses

    def save(self):
        model = {
            'model': self.network.state_dict(),
            'labels': self.labels
        }
        p = self.parameters
        name = f"{self.basepath.stem}_{p}"
        modelpath = self.basepath.with_stem(name)
        torch.save(model, modelpath)
