"""
Created on Sun May 22 15:48:33 2022
@author: armin

SSD network modules.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from typing import Optional, Sequence, Tuple

import torch
from torch import nn
from torchvision.models import get_model, WeightsEnum


class ResNet(nn.Module):
    """
    Original SSD300v1.1 ResNet backbone by NVIDIA.
    It serves as the common feature extractor for other networks.
    """
    OUT_CHANNELS = {
        'resnet18':  [256, 512, 512, 256, 256, 128],
        'resnet34':  [256, 512, 512, 256, 256, 256],
        'resnet50':  [1024, 512, 512, 256, 256, 256],
        'resnet101': [1024, 512, 512, 256, 256, 256],
        'resnet152': [1024, 512, 512, 256, 256, 256],
    }

    def __init__(self, name:str='resnet50', weights:Optional[WeightsEnum | str]=None):
        """
        Parameters
        ----------
        name : str, optional
            torchvision ResNet variant, a key of OUT_CHANNELS. The default is 'resnet50'.
        weights : optional
            torchvision weights of the variant (enum or name), None for no pretrained weights. The default is None.
        """
        super().__init__()
        self.out_channels = ResNet.OUT_CHANNELS[name]
        backbone = get_model(name, weights=weights)
        self.feature_extractor = nn.Sequential(*list(backbone.children())[:7])

        conv4_block1 = self.feature_extractor[-1][0]
        conv4_block1.conv1.stride = (1, 1)
        conv4_block1.conv2.stride = (1, 1)
        conv4_block1.downsample[0].stride = (1, 1)

    def forward(self, x:torch.Tensor) -> torch.Tensor:
        x = self.feature_extractor(x)
        return x


class SSD300(nn.Module):
    """
    Original SSD300v1.1 network by NVIDIA.
    It has been modified to be compatible with jit compiling by omitting unsupported python constructs.
    """
    def __init__(self, nlabels:int=81, backbone:Optional[nn.Module]=None):
        super().__init__()
        # NOTE: no default instance as argument: it would be created at import and shared by all networks.
        self.feature_extractor = backbone if backbone is not None else ResNet()
        self.label_num = nlabels  # 81: number of COCO classes, including background
        self.num_defaults = [4, 6, 6, 6, 4, 4]
        self.additional_blocks = nn.ModuleList()
        self.loc = nn.ModuleList()
        self.conf = nn.ModuleList()

        self._build_additional_features()

        for nd, oc in zip(self.num_defaults, self.feature_extractor.out_channels):
            self.loc.append(nn.Conv2d(oc, nd * 4, kernel_size=3, padding=1))
            self.conf.append(nn.Conv2d(oc, nd * self.label_num, kernel_size=3, padding=1))

    def _build_additional_features(self) -> None:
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

    def forward(self, x:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
    Construction, initialization and loading of weights are done by detectors.factory.createSSD().
    NOTE: simplification afforded change of parameters, so the model file is not compatible to the original one.
    """
    def __init__(self, nlabels:int=81, npriors:Sequence[int]=(4, 6, 6, 6, 4, 4), backbone:Optional[nn.Module]=None):
        super().__init__()
        self.nlabels = nlabels
        self.npriors = npriors
        # NOTE: no default instance as argument: it would be created at import and shared by all networks.
        self.feature_blocks = nn.ModuleList((backbone if backbone is not None else ResNet(),))
        self.loc = nn.ModuleList()
        self.conf = nn.ModuleList()

        self._build_additional_layers()
        self._build_regression_layers()

    def _build_additional_layers(self) -> None:
        input_size = self.feature_blocks[0].out_channels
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

    def _build_regression_layers(self) -> None:
        for np, oc in zip(self.npriors, self.feature_blocks[0].out_channels):
            self.loc.append(nn.Conv2d(oc, np * 4, kernel_size=3, padding=1))
            self.conf.append(nn.Conv2d(oc, np * self.nlabels, kernel_size=3, padding=1))

    def forward(self, x:torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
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
