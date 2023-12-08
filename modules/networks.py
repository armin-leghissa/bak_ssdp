"""
Created on Sun May 22 15:48:33 2022
@author: armin

SSD network modules.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import torch
from torch import nn
from torchvision.models.resnet import resnet18, resnet34, resnet50, resnet101, resnet152, \
                                      ResNet18_Weights, ResNet34_Weights, ResNet50_Weights, ResNet101_Weights, ResNet152_Weights
from enum import IntEnum, auto, unique


@unique
class Learning(IntEnum):
    NoLearning = 0
    Heads = auto()
    Features = auto()
    #Complete = auto()

    def __str__(self):
        return self.name[0].lower()

    def __repr__(self):
        return self.name


class ResNet(nn.Module):
    """
    Original SSD300v1.1 ResNet backbone by NVIDIA.
    It serves as the common feature extractor for other networks.
    """
    def __init__(self, backbone='resnet50', backbone_path=None):
        super().__init__()
        if backbone == 'resnet18':
            backbone = resnet18(weights=ResNet18_Weights.DEFAULT) if not backbone_path else resnet18()
            self.out_channels = [256, 512, 512, 256, 256, 128]
        elif backbone == 'resnet34':
            backbone = resnet34(weights=ResNet34_Weights.DEFAULT) if not backbone_path else resnet34()
            self.out_channels = [256, 512, 512, 256, 256, 256]
        elif backbone == 'resnet50':
            backbone = resnet50(weights=ResNet50_Weights.DEFAULT) if not backbone_path else resnet50()
            self.out_channels = [1024, 512, 512, 256, 256, 256]
        elif backbone == 'resnet101':
            backbone = resnet101(weights=ResNet101_Weights.DEFAULT) if not backbone_path else resnet101()
            self.out_channels = [1024, 512, 512, 256, 256, 256]
        else:  # backbone == 'resnet152':
            backbone = resnet152(weights=ResNet152_Weights.DEFAULT) if not backbone_path else resnet152()
            self.out_channels = [1024, 512, 512, 256, 256, 256]
        if backbone_path:
            backbone.load_state_dict(torch.load(backbone_path))

        self.feature_extractor = nn.Sequential(*list(backbone.children())[:7])

        conv4_block1 = self.feature_extractor[-1][0]
        conv4_block1.conv1.stride = (1, 1)
        conv4_block1.conv2.stride = (1, 1)
        conv4_block1.downsample[0].stride = (1, 1)

    def forward(self, x):
        x = self.feature_extractor(x)
        return x


class SSD300(nn.Module):
    """
    Original SSD300v1.1 network by NVIDIA.
    It has been modified to be compatible with jit compiling by omitting unsupported python constructs.
    """
    def __init__(self, backbone=ResNet('resnet50')):
        super().__init__()
        self.feature_extractor = backbone
        self.label_num = 81  # number of COCO classes
        self.num_defaults = [4, 6, 6, 6, 4, 4]
        self.additional_blocks = nn.ModuleList()
        self.loc = nn.ModuleList()
        self.conf = nn.ModuleList()

        self._build_additional_features()

        for nd, oc in zip(self.num_defaults, self.feature_extractor.out_channels):
            self.loc.append(nn.Conv2d(oc, nd * 4, kernel_size=3, padding=1))
            self.conf.append(nn.Conv2d(oc, nd * self.label_num, kernel_size=3, padding=1))

        self._init_weights()

    def _build_additional_features(self):
        input_size = self.feature_extractor.out_channels
        for i, (input_size, output_size, channels) in enumerate(zip(input_size[:-1], input_size[1:], [256, 256, 128, 128, 128])):
            if i < 3:
                layer = nn.Sequential(
                    nn.Conv2d(input_size, channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels, output_size, kernel_size=3, padding=1, stride=2, bias=False),
                    nn.BatchNorm2d(output_size),
                    nn.ReLU(inplace=True),
                )
            else:
                layer = nn.Sequential(
                    nn.Conv2d(input_size, channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels, output_size, kernel_size=3, bias=False),
                    nn.BatchNorm2d(output_size),
                    nn.ReLU(inplace=True),
                )

            self.additional_blocks.append(layer)

    def _init_weights(self):
        layers = [*self.additional_blocks, *self.loc, *self.conf]
        for layer in layers:
            for param in layer.parameters():
                if param.dim() > 1: nn.init.xavier_uniform_(param)

    def forward(self, x):
        """
        Pass image or batch through the ssd network.
        Where following sizes are used:
            B = batchsize
            S = priors for specific feature map

        Parameters
        ----------
        x : torch.Tensor
            image or batch of images Bx3x300x300.

        Returns
        -------
        locs : torch.Tensor
            locations tensor, normalized relative coordinates, Bx4x8732.
        scores : torch.Tensor
            confidences tensor (coco), Bx81x8732.
        """
        # Passing input through backbone and additional blocks, we get 6 outputs for:
        # Feature Map 38x38x4, 19x19x6, 10x10x6, 5x5x6, 3x3x4, 1x1x4
        x = self.feature_extractor(x)
        detection_feed = [x]
        for l in self.additional_blocks:
            x = l(x)
            detection_feed.append(x)

        # pass 6 feature maps to layers location and confidence, respectively
        # so we get 12 outputs: 6 locations and 6 confidences
        locs=[]
        scores=[]
        for i, (l, c) in enumerate(zip(self.loc, self.conf)):
            f = detection_feed[i]
            n = f.size(0)
            # Shape the classifier to the view of bboxes: Bx4xS, Bx81xS
            locs.append(l(f).reshape(n, 4, -1))
            scores.append(c(f).reshape(n, self.label_num, -1))

        # SSD300 returns 2 tensors for locations and confidences: Bx4x8732, Bx81x8732
        locs  = torch.cat(locs, 2).contiguous()
        scores = torch.cat(scores, 2).contiguous()
        return locs, scores


class SSD301(nn.Module):
    """
    Original SSD300v1.1 network by NVIDIA, but further optimized version.
    It has a simplified loop in forward() in order to foster execution speed.
    It additionally supports internal init functions for several learning modes.
    NOTE: simplification afforded change of parameters, so the model file is not compatible to the original one.
    """
    def __init__(self, nlabels=81, npriors=(4, 6, 6, 6, 4, 4), backbone=ResNet('resnet50')):
        super().__init__()
        self.nlabels = nlabels
        self.npriors = npriors
        self.feature_blocks = nn.ModuleList((backbone,))
        self.loc = nn.ModuleList()
        self.conf = nn.ModuleList()

        self._build_additional_layers()
        self._build_regression_layers()
        self._init_weights()

    def _build_additional_layers(self, learning=Learning.NoLearning):
        backbone = self.feature_blocks[0]
        input_size = backbone.out_channels

        if learning == Learning.Features:
            self.feature_blocks = nn.ModuleList((backbone,))
        elif learning == Learning.Heads:
            return

        for i, (input_size, output_size, channels) in enumerate(zip(input_size[:-1], input_size[1:], [256, 256, 128, 128, 128])):
            if i < 3:
                layer = nn.Sequential(
                    nn.Conv2d(input_size, channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels, output_size, kernel_size=3, padding=1, stride=2, bias=False),
                    nn.BatchNorm2d(output_size),
                    nn.ReLU(inplace=True),
                )
            else:
                layer = nn.Sequential(
                    nn.Conv2d(input_size, channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(channels),
                    nn.ReLU(inplace=True),
                    nn.Conv2d(channels, output_size, kernel_size=3, bias=False),
                    nn.BatchNorm2d(output_size),
                    nn.ReLU(inplace=True),
                )

            self.feature_blocks.append(layer)

    def _build_regression_layers(self, learning=Learning.NoLearning):
        if learning != Learning.NoLearning:
            self.loc = nn.ModuleList()
            self.conf = nn.ModuleList()
        for np, oc in zip(self.npriors, self.feature_blocks[0].out_channels):
            self.loc.append(nn.Conv2d(oc, np * 4, kernel_size=3, padding=1))
            self.conf.append(nn.Conv2d(oc, np * self.nlabels, kernel_size=3, padding=1))

    def _init_weights(self, learning=Learning.NoLearning):
        if learning == Learning.Heads:
            layers = [*self.loc, *self.conf]
        elif learning == Learning.Features:
            # block 0 is the backbone and therefore excluded
            layers = [*self.feature_blocks[1:], *self.loc, *self.conf]
        else:
            layers = []
        for layer in layers:
            for param in layer.parameters():
                if param.dim() > 1: nn.init.xavier_uniform_(param)

    def forward(self, x):
        """
        Pass image or batch through the ssd network.
        Where following sizes are used:
            B = batchsize
            C = classes count
            P = priors count

        Parameters
        ----------
        x : torch.Tensor
            image or batch of images Bx3x300x300.

        Returns
        -------
        locs : torch.Tensor
            locations tensor, normalized relative coordinates, Bx4xP.
        scores : torch.Tensor
            scores tensor (coco), BxCxP.
        """
        locs=[]
        scores=[]

        # successive pass through backbone and additional blocks: feature maps: 38x38x4, 19x19x6, 10x10x6, 5x5x6, 3x3x4, 1x1x4
        for fblock, loc, conf in zip(self.feature_blocks, self.loc, self.conf):
            x = fblock(x)
            n = x.size(0)
            # pass through location and confidence layers produces: Bx4xS, Bx81xS
            locs.append(loc(x).reshape(n, 4, -1))
            scores.append(conf(x).reshape(n, self.nlabels, -1))

        # SSD300 returns 2 tensors for locations and scoreses: Bx4x8732, Bx81x8732
        locs  = torch.cat(locs, 2).contiguous()
        scores = torch.cat(scores, 2).contiguous()
        return locs, scores
