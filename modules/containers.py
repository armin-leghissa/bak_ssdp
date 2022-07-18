"""
Created on Sun Jul 10 18:11:38 2022
@author: armin

Container modules.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from typing import Tuple
from torch import nn, Tensor
import torch as t


class SSDPipeline(nn.Module):
    """
    Pipeline module for training/evaluation.
    It composes and executes the logic of proprocessor, encoding, ssd network and loss function.
    """
    def __init__(self, preprocess, encode, network, lossfn):
        super().__init__()
        self.preprocess = preprocess
        self.encode = encode
        self.network = network
        self.lossfn = lossfn

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        with t.no_grad():
            frames, boxes, classes = self.preprocess(x)

        plocs, pscores = self.network(frames)

        with t.no_grad():
            tlocs, tscores = self.encode(boxes, classes)

        loss = self.lossfn(plocs, pscores, tlocs, tscores)
        return loss
