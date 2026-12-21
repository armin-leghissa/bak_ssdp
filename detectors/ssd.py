"""
Created on Sun May 22 16:44:36 2022
@author: armin

This module contains classes for detection, training and evaluation of ssd network architectures.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env
import constants as C

from detectors import defaultboxes, config
from detectors.factory import createSSD, Learning
from data.pdestre import A

from modules import networks as N
from modules import decoding as D
from modules import encoding as E
from modules import transforms as TT
from modules import loss as L
from modules import metrics as MT
from modules import containers as CC
from util.timing import Timer

import os
from pathlib import Path
import math
import numpy as np

from typing import Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR


# Extractor with processors with (mostly) original parameters,
# working best with original SSD300 detector of 80 classes.
defaultExtractor = dict(
    decode=D.BBoxDecode(defaultboxes.xywh(**config.SSD300_PDESTRE)),
    filter=D.MultiLabelNMS(score_treshold=0.25, max_output=64),
    postprocess=D.PostProcess()
)


def setTrainMode(module:nn.Module):
    """
    Put a module into training mode, but keep frozen batch norm layers in eval mode.

    A batch norm layer with frozen parameters (requires_grad=False) belongs to a frozen
    part of the network, e.g. the pretrained backbone. In training mode its running
    statistics would still be overwritten by the training batches, so it stays in eval mode.
    Works for eager and compiled modules.

    Parameters
    ----------
    module : torch.nn.Module
        Module or pipeline to put into training mode.
    """
    module.train()
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm) and not any(p.requires_grad for p in m.parameters()):
            m.eval()


class SSDDetector():
    """
    New nn.Module based detector (inference only) for SSD/SSDP.
    This simply glues preprocess, SSD network and decoding/postprocessing together and performs optimization.
    NOTE: the detector relies on the unified model format, see /tools/ssdUnify.py
    """
    def __init__(
            self,
            preprocess=TT.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD),
            extractor=None,
            modelfile=env.SSD300,
            network=N.SSD300,
            optimized=(not C.DEBUG)
        ):
        self.optimized = optimized

        # load model: network is the class, the factory constructs it
        network, self.labels = createSSD(Learning.Inference, path=modelfile, network=network)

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

        # compile (lazily, at the first run) with inference specific optimizations: freezing folds the fixed
        # weights into the graph (constant folding, e.g. batch norm into convolutions).
        if optimized:
            self.process = torch.compile(process, options={'freezing': True})
        else:
            self.process = process

    def run(self, x:torch.Tensor) -> Tuple[torch.Tensor, ...]:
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
    """
    Training parameters of SSDTrainer.

    Only the typically varied parameters are part of the model and plot names (see __str__()),
    lr_end and warmup are not.
    """
    def __init__(self,
            attribute,
            epochs,
            batchsize,
            weightdecay,
            lr_start,
            lr_end=5e-5,
            warmup=300,
            tmode=Learning.Features
        ):
        """
        Parameters
        ----------
        attribute : str
            P-DESTRE attribute to train (see data.pdestre.A), selects the heads and the labels.
        epochs : int
            Number of epochs.
        batchsize : int
            Training batch size (the test batch size is twice as large).
        weightdecay : float
            Weight decay of AdamW (not applied to biases and 1-d parameters).
        lr_start : float
            Peak learning rate, reached after the warmup.
        lr_end : float, optional
            Final learning rate of the cosine annealing, must not exceed lr_start. The default is 5e-5.
        warmup : int, optional
            Number of iterations (batches) of the linear warmup. The default is 300.
        tmode : Learning, optional
            Training mode, i.e. which layers are trained (see detectors.factory.createSSD()), not Inference.
            The default is Learning.Features.
        """
        assert lr_end <= lr_start, f"lr_end ({lr_end}) must not exceed lr_start ({lr_start})"
        assert tmode != Learning.Inference, "tmode must be a learning mode, not Inference"

        # hyperparameters
        self.epochs         = epochs
        self.batchsize      = batchsize
        self.weightdecay    = weightdecay
        self.lr_start       = lr_start
        self.lr_end         = lr_end
        self.warmup         = warmup

        # network construction parameters
        self.attribute      = attribute
        self.tmode          = tmode

    def __str__(self):
        """
        Creates string like: mode_attr_e1-b10-l4m3-w5m4.
        This is used for creating names of models and plots.
        """
        l = Parameters.ff(self.lr_start)
        w = Parameters.ff(self.weightdecay)
        hyper = f"e{self.epochs}-b{self.batchsize:02d}-l{l}-w{w}"
        return f"{self.tmode}_{self.attribute}_{hyper}"

    def __repr__(self):
        l = Parameters.ff(self.lr_start)
        w = Parameters.ff(self.weightdecay)
        m = repr(self.tmode)
        return f"{m}, {self.attribute}, e={self.epochs}, b={self.batchsize}, l={l}, w={w}"

    def toDict(self) -> dict:
        """All parameters as a dict of plain values (tmode by name), e.g. for the model file."""
        return {**vars(self), 'tmode': self.tmode.name}

    @staticmethod
    def fromDict(d:dict) -> 'Parameters':
        """Parameters from toDict()."""
        return Parameters(**{**d, 'tmode': Learning[d['tmode']]})

    def ff(num):
        n = np.format_float_scientific(num, exp_digits=1)
        n = n.replace('.e-', 'm')
        n = n.replace('e-', 'm')
        return n


class SSDTrainer:
    def __init__(self, trainset, testset, granularity=(50, 500), optimized=(not C.DEBUG), modelfile=env.SSD301):
        # model file of the network construction (see detectors.factory.createSSD()), None: ImageNet backbone (Features)
        self.modelfile      = modelfile
        self.network        = None
        self.labels         = None
        self.parameters     = None
        self.name           = None
        self.duration       = "00:00"

        self.trainset       = trainset
        self.testset        = testset
        self.granularity    = granularity
        self.optimized      = optimized

    def _init_network(self):
        p = self.parameters
        self.network, self.labels = createSSD(p.tmode, p.attribute, self.modelfile)

    def _check_datasets(self):
        """
        Ensure that both datasets deliver the labels of all attributes.

        The attribute is selected by the pipelines from the training parameters, so it always
        matches the heads of the network. A dataset which already selects an attribute
        (getlabels in its transform) would be trained silently with wrong labels.

        Raises
        ------
        ValueError
            If a dataset does not deliver labels of shape MxA.count().
        """
        for name, dataset in (('trainset', self.trainset), ('testset', self.testset)):
            _, _, labels = dataset[0]
            if labels.dim() != 2 or labels.shape[-1] != A.count():
                raise ValueError(
                    f"{name} must deliver the labels of all {A.count()} attributes, got shape {tuple(labels.shape)}. "
                    "The trainer selects the attribute from the training parameters, so use getlabels=None in the dataset transform."
                )

    def _init_pipelines(self):
        # create pipelines, the label attribute is selected from the training parameters (like the heads).
        priors = defaultboxes.ltrb(**config.SSD300_PDESTRE)
        attribute = A.index(self.parameters.attribute)
        trainpipeline = CC.SSDPipeline(
            TT.SSDTrainPP(getlabels=attribute),
            E.SSDEncoding(priors),
            self.network,
            L.SSDLoss()
        )
        # AP protocol (COCO/NVIDIA): NMS across classes as in deployment, but IoU 0.5 and a low score treshold
        # (complete PR curve); the deployment operating point (ssdp301: IoU 0.4, score 0.25) is chosen separately
        metric = MT.DetectionMetrics(
            D.BBoxDecode(defaultboxes.xywh(**config.SSD300_PDESTRE)),
            D.SingleLabelNMS(iou_treshold=0.5, score_treshold=0.01, topk=300),
            classes=len(self.labels),
            capacity=len(self.testset),
        )
        evalpipeline = CC.SSDEvalPipeline(
            TT.SSDEvalPP(getlabels=attribute),
            E.SSDEncoding(priors),
            self.network,
            L.SSDLoss(),
            metric
        )

        # NOTE: both pipelines share the network, so train/eval mode is set right
        # before usage, see _train_epoch() and _test().
        trainpipeline.cuda()
        evalpipeline.cuda()

        # compile (lazily, at the first call), static shapes: the smaller last test batch is compiled once more.
        # NOTE: the eval pipeline must not be frozen (inductor freezing, as in the detector): freezing folds the
        # weights into the graph as constants, so evaluation would use outdated weights.
        # NOTE: no CUDA graphs (mode='reduce-overhead'): both pipelines share the network.
        if self.optimized:
            self.trainpipeline = torch.compile(trainpipeline, dynamic=False)
            self.evalpipeline = torch.compile(evalpipeline, dynamic=False)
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
        self.optimizer = AdamW(mparams, lr=p.lr_start, weight_decay=p.weightdecay, fused=True)

    def _init_scheduler(self):
        """
        Create the learning rate scheduler: linear warmup, followed by cosine annealing.

        The learning rate rises linearly from lr_start/warmup to lr_start within the warmup iterations,
        then it decreases along a half cosine to lr_end at the end of the training (one step per batch).
        The warmup is limited to the total number of iterations, so lr_start is reached even for short trainings.
        NOTE: NVIDIA's original project also uses a warmup of 300 iterations.
        """
        p = self.parameters
        total = p.epochs * len(self.trainloader)
        warmup = min(p.warmup, total)
        end = p.lr_end / p.lr_start

        def factor(step):
            if step < warmup:
                return (step + 1) / warmup
            t = (step - warmup) / max(1, total - warmup)
            return end + (1 - end) * 0.5 * (1 + math.cos(math.pi * t))

        self.scheduler = LambdaLR(self.optimizer, factor)

    def _init_loaders(self):
        # leave 2 cores for the main process; process_cpu_count() respects the CPU affinity, may be None.
        wt = max(1, (os.process_cpu_count() or 1) - 2)
        we = 4
        bstrain = self.parameters.batchsize
        bstest  = 2*bstrain
        # drop_last: batch norm layers in training mode need more than one value per channel,
        # the last additional block has 1x1 outputs, so a last batch of size 1 would fail.
        # persistent workers: no process recreation each epoch/evaluation (less overhead), at the cost of memory.
        # shuffle: a new frame order per epoch (the datasets are in video order), fixed seed for reproducibility.
        shuffle = torch.Generator().manual_seed(0)
        self.trainloader = DataLoader(
            self.trainset,
            batch_size=bstrain,
            shuffle=True,
            generator=shuffle,
            pin_memory=True,
            num_workers=wt,
            drop_last=True,
            persistent_workers=True)
        self.testloader  = DataLoader(
            self.testset,
            batch_size=bstest,
            pin_memory=True,
            num_workers=we,
            persistent_workers=True)

    def _test(self):
        """
        Evaluate the network on the test set.

        The network runs in eval mode without gradients (no autograd graphs are kept),
        afterwards the training mode is restored.

        Returns
        -------
        loss : torch.Tensor
            Median of the batch losses.
        metrics : torch.Tensor
            mAP@0.5 and person AP@0.5, on the GPU, see DetectionMetrics.
        duration : Timer
            Duration of the test run.
        """
        duration = Timer(millis=False)
        losses = []

        self.evalpipeline.eval()
        self.evalpipeline.metric.reset()
        with torch.no_grad():
            for fbc in self.testloader:
                losses.append(self.evalpipeline(fbc))
            metrics, _ = self.evalpipeline.metric.compute()
        setTrainMode(self.trainpipeline)

        return torch.stack(losses).median().cpu(), metrics, duration

    def _train_epoch(self, iteration):
        """
        Train the network for one epoch.

        Parameters
        ----------
        iteration : int
            Global (0-based) iteration counter over all epochs at the start of this epoch.

        Returns
        -------
        tlosses : list of torch.Tensor
            Recorded training losses: mean loss of all batches since the previous record, on the GPU.
        tpoints : list of float
            Global iterations of the recorded training losses: centers of the averaged intervals.
        elosses : list of torch.Tensor
            Recorded evaluation losses.
        emetrics : list of torch.Tensor
            Recorded evaluation metrics (mAP@0.5, person AP@0.5), on the GPU.
        epoints : list of int
            Global iterations of the recorded evaluation losses.
        iteration : int
            Global iteration counter at the end of this epoch.
        """
        duration = Timer(millis=False)
        tlosses = []
        tpoints = []
        elosses = []
        emetrics = []
        epoints = []
        data    = iter(self.trainloader)
        batches = len(self.trainloader)

        # iterations for train and evaluation loss
        nt, ne = self.granularity

        # sum of the training losses since the last record, kept on the GPU (no synchronization per batch)
        tsum = torch.zeros((), device='cuda')
        tnum = 0

        setTrainMode(self.trainpipeline)
        # b: 1-based batch index within this epoch, it: 1-based global iteration
        for b, fbc in enumerate(data, start=1):
            loss = self.trainpipeline(fbc)
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            self.scheduler.step()

            it = iteration+1
            last = (b == batches)
            tsum += loss.detach()
            tnum += 1

            # only record and print status all nt batches and at the end of the epoch
            if (it % nt == 0) or last:
                tl = tsum / tnum
                curr_lr = self.optimizer.param_groups[0]['lr']
                # NOTE: item() synchronizes, but only once per record.
                print(f"\tBatch {it:>6}:\tduration: {duration}, tloss: {tl.item():.02f}, lr: {curr_lr:.1e}")
                tlosses.append(tl)
                tpoints.append(iteration - (tnum-1)/2)
                tsum.zero_()
                tnum = 0

            # only test all ne batches to shorten training time, but at the start and end of the epoch
            if (it % ne == 0) or last or (it == 1):
                el, em, ed = self._test()
                mAP, pAP = em.tolist()
                print(f"\t\t\t\t\tduration: {ed}, eloss: {el.item():.02f}, mAP: {mAP:.3f}, pAP: {pAP:.3f}")
                elosses.append(el)
                emetrics.append(em)
                epoints.append(iteration)
                duration.begin()

            iteration += 1

        return tlosses, tpoints, elosses, emetrics, epoints, iteration

    def train(self, parameters:Parameters, name:str|None=None):
        """
        Train a network with the given parameters and save it (see save()).

        Parameters
        ----------
        parameters : Parameters
            Training parameters.
        name : str, optional
            Model name. The default is None: str() of the parameters.

        Returns
        -------
        tuple
            Plot data: train points, train losses, eval points, eval losses, eval metrics (Ex2: mAP, person AP).
        """
        self.parameters = p = parameters
        self.name = str(p) if name is None else name
        self._check_datasets()
        self._init_loaders()
        self._init_network()
        self._init_pipelines()
        self._init_optimizer()
        self._init_scheduler()

        iteration = 0
        tlosses = []
        tpoints = []
        elosses = []
        emetrics = []
        epoints = []
        duration = Timer(millis=False)
        duration_complete = Timer(millis=False)

        batches = len(self.trainloader)
        images = len(self.trainloader.dataset)
        print(f"Start Training: {batches}@{p.batchsize} batches ({images} images), {p.epochs} epochs:")
        duration_complete.begin()

        for epoch in range(0, p.epochs):
            duration.begin()
            tl, tp, el, em, ep, iteration = self._train_epoch(iteration)
            print(f"Epoch {epoch:>6}: duration: {duration}, loss: {tl[-1]:.02f}")
            tlosses.extend(tl)
            tpoints.extend(tp)
            elosses.extend(el)
            emetrics.extend(em)
            epoints.extend(ep)

        # finalize and save
        self.duration = str(duration_complete)
        self.save()

        # finally construct plot data
        tlosses = torch.stack(tlosses).cpu().numpy()
        elosses = torch.tensor(elosses).numpy()
        emetrics = torch.stack(emetrics).cpu().numpy()
        epoints = torch.tensor(epoints).numpy()
        xs = np.array(tpoints)
        return xs, tlosses, epoints, elosses, emetrics

    def save(self):
        model = {
            'model': self.network.state_dict(),
            'labels': self.labels,
            'attribute': self.parameters.attribute,
            'parameters': self.parameters.toDict(),
            # provenance: base model of the transfer learning (None: ImageNet backbone), train split and its seed
            'training': {
                'basemodel': None if self.modelfile is None else Path(self.modelfile).name,
                # plain float: numpy scalars are rejected by torch.load(weights_only=True)
                'split': float(self.trainset.split) if hasattr(self.trainset, 'split') else None,
                'seed': getattr(self.trainset, 'seed', None),
                'duration': self.duration,
            },
        }
        torch.save(model, env.getModelPath(self.name))
