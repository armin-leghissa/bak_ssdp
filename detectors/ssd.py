"""
Created on Sun May 22 16:44:36 2022
@author: armin

This module contains classes for detection, training and evaluation of ssd network architectures.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env
import constants as C

from detectors import defaultboxes
from detectors import config

from modules import networks as N
from modules import decoding as D
from modules import encoding as E
from modules import transforms as TT
from modules import loss as L
from modules import containers as CC
from util.timing import Timer

from collections import namedtuple as NTuple
import os

import torch
from torch import nn, jit
from torch.utils.data import DataLoader
from torch.optim.lr_scheduler import MultiStepLR
from torch.optim.adam import Adam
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


SSDParameter = NTuple(
    typename='SSDParameter',
    field_names=[
        'epochs',
        'batchsize',
        'milestones',
        'learningrate',
        'momentum',
        'weightdecay',
    ]
)


class SSDTrainer:
    def __init__(self, network, basemodel, snapshotname, parameters:SSDParameter, trainset, testset, optimize=True):
        self.network = network
        self.basemodel = basemodel
        self.snapshotname = snapshotname
        self.parameters = parameters

        self._init_network(basemodel)
        self._init_pipelines(optimize)
        self._init_optimizer()
        self._init_loaders(trainset, testset)

    def _init_network(self, modelpath):
        self.load(modelpath)

        # freeze all but regression layers, which we want to train.
        for param in self.network.feature_blocks.parameters():
            param.requires_grad = False

    def _init_pipelines(self, optimize):
        # create pipelines
        priors = defaultboxes.ltrb(**config.SSD300_PDESTRE)
        trainpipeline = CC.SSDPipeline(
            TT.SSDTrainPP(),
            E.SSDEncoding0(priors),
            self.network,
            L.SSDLoss()
        )
        # evalpipeline = CC.SSDPipeline(
        #     TT.SSDEvalPP(),
        #     E.SSDEncoding0(priors),
        #     self.network,
        #     L.SSDLoss()
        # )

        # optimizing where applicable
        trainpipeline.cuda().train()
        #evalpipeline.cuda().eval()

        if optimize:
            self.trainpipeline = jit.script(trainpipeline)
            #evalpipeline = jit.script(evalpipeline)
            #self.evalpipeline = jit.optimize_for_inference(evalpipeline)
        else:
            self.trainpipeline = trainpipeline
            #self.evalpipeline = evalpipeline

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
        # lr calculation also taken from original project:
        lr = p.learningrate * (p.batchsize / 32)
        self.optimizer = Adam(mparams, lr=lr,  weight_decay=p.weightdecay)
        self.scheduler = MultiStepLR(self.optimizer, milestones=p.milestones, gamma=0.1)

    def _init_loaders(self, trainset, testset):
        w = os.cpu_count()
        bstrain = self.parameters.batchsize
        #bstest  = 2*bstrain
        self.trainloader = DataLoader(trainset, batch_size=bstrain, pin_memory=True, num_workers=2, shuffle=True)
        #self.testloader  = DataLoader(testset, batch_size=bstest, pin_memory=True, num_workers=w, shuffle=False)

    def train_epoch(self, iteration):
        duration = Timer(millis=False)
        losses = []
        data = iter(self.trainloader)
        n = 10*(32/self.parameters.batchsize)

        while True:
            try:
                fbc = next(data)
                loss = self.trainpipeline(fbc)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

                # only print status all n batches
                if iteration % n == 0:
                    print(f"\tBatch {iteration:>6}: duration: {duration}, loss: {loss.item():.02f}")

                iteration += 1
                losses.append(loss.detach())

            except StopIteration as si:
                # make iteration stop visible if not due to regular end
                if si.args: print(f"\tEnded epoch: {si}")
                break

        return losses, iteration

    def train(self, startepoch=0, iteration=0):
        losses = []
        duration = Timer(millis=False)

        batches = len(self.trainloader)
        images = len(self.trainloader.dataset)
        print(f"Start Training: {batches}@{self.parameters.batchsize} batches ({images} images), {self.parameters.epochs} epochs:")

        for epoch in range(startepoch, self.parameters.epochs):
            duration.begin()
            elosses, iteration = self.train_epoch(iteration)
            print(f"Epoch {epoch:>6}: duration: {duration}, loss: {elosses[-1]:.02f}")
            self.scheduler.step()
            losses.extend(elosses)

        self.save()
        return torch.tensor(losses).cpu()

    def load(self, modelpath):
        model = torch.load(modelpath)
        self.network.load_state_dict(model['model'])
        self.labels = model['labels']


    def save(self):
        model = {
            'model': self.network.state_dict(),
            'labels': self.labels
        }
        name = f"{self.basemodel.stem}_{self.snapshotname}"
        modelpath = self.basemodel.with_stem(name)
        torch.save(model, modelpath)
