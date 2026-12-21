"""
Created on Sun Jul 10 18:11:38 2022
@author: armin

Container modules.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from typing import Tuple
from torch import nn, Tensor
import torch as t


class Sequential(nn.Sequential):
    """
    Sequential which supports a 3-tuple of tensors as input.
    The nn.Sequential isn't able to correctly infer the input type.
    See: https://github.com/pytorch/pytorch/issues/19808#
    """
    def forward(self, inputs:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        for module in self.children():
            inputs = module(inputs)
        return inputs


class SSDPipeline(nn.Module):
    """
    Pipeline module for training/testing.
    It composes and executes the logic of proprocessor, encoding, ssd network and loss function.
    """
    def __init__(self, preprocess:nn.Module, encode:nn.Module, network:nn.Module, lossfn:nn.Module):
        super().__init__()
        self.preprocess = preprocess
        self.encode = encode
        self.network = network
        self.lossfn = lossfn

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tensor:
        with t.no_grad():
            frames, boxes, classes = self.preprocess(x)

        plocs, pscores = self.network(frames)

        with t.no_grad():
            tlocs, tscores = self.encode(boxes, classes)

        loss = self.lossfn(plocs, pscores, tlocs, tscores)
        return loss


class SSDEvalPipeline(SSDPipeline):
    """
    Pipeline module for evaluation: as SSDPipeline, additionally the predictions and the ground truth
    are passed to a metric module (side branch), which accumulates its results, see metrics.DetectionMetrics.
    """
    def __init__(self, preprocess:nn.Module, encode:nn.Module, network:nn.Module, lossfn:nn.Module, metric:nn.Module):
        super().__init__(preprocess, encode, network, lossfn)
        self.metric = metric

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tensor:
        with t.no_grad():
            frames, boxes, classes = self.preprocess(x)

        plocs, pscores = self.network(frames)

        with t.no_grad():
            tlocs, tscores = self.encode(boxes, classes)

        loss = self.lossfn(plocs, pscores, tlocs, tscores)

        # NOTE: after the loss, the metric decodes the box predictions in-place.
        with t.no_grad():
            self.metric((plocs, pscores), (boxes, classes))
        return loss
