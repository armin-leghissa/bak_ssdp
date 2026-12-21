"""
Created on Sat Sep 10 15:30:14 2022
@author: armin

Factory for constructing SSD networks: for inference and for several transfer learning modes.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env
from modules.networks import ResNet, SSD300, SSD301
from data.pdestre import L

import torch
from torch import nn
from torchvision.models import ResNet50_Weights
from pathlib import Path
from typing import Dict, Optional, Tuple
from enum import IntEnum, unique


# ImageNet weights of the backbone, if not loaded from a model file. Fixed version instead of torchvision's DEFAULT,
# which may change with an update. V2 differs from NVIDIA's (V1, pretrained=True) only in the values.
BACKBONE_WEIGHTS = ResNet50_Weights.IMAGENET1K_V2


@unique
class Learning(IntEnum):
    """Construction mode of createSSD(): inference or the respective transfer learning mode."""
    Inference = 0
    Heads = 1
    Features = 2
    Complete = 3

    def __str__(self):
        return self.name[0].lower()

    def __repr__(self):
        return self.name


def _prefixed(state:Dict[str, torch.Tensor], prefix:str) -> Dict[str, torch.Tensor]:
    """Entries of a state dict below prefix, with the prefix removed."""
    return {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}


def _xavier(*modules:nn.Module):
    """Xavier initialization of the weights (not biases, not batch norm) of the given modules."""
    for module in modules:
        for param in module.parameters():
            if param.dim() > 1: nn.init.xavier_uniform_(param)


def _freeze(module:nn.Module):
    for param in module.parameters():
        param.requires_grad = False


def modelAttribute(path:Path) -> Optional[str]:
    """
    P-DESTRE attribute of a model file (see data.pdestre.A), None for a model without attribute (e.g. NVIDIA's COCO
    models). Memory mapped: the weights are not read.
    """
    return torch.load(path, mmap=True).get('attribute')


def createSSD(
        learning:Learning=Learning.Inference,
        attribute:Optional[str]=None,
        path:Optional[Path]=env.SSD301,
        network:type=SSD301
    ) -> Tuple[nn.Module, Tuple[str, ...]]:
    """
    Construct an SSD network for inference or transfer learning: structure, weights, initialization, frozen layers.
    The networks only build their structure, this factory checks the arguments and decides how the
    network is constructed and initialized. Only the needed weights are loaded.

    ============  ==========================================  ==================  ==============
    learning      weights                                     xavier              frozen
    ============  ==========================================  ==================  ==============
    Inference     all from path (required)                    –                   –
    Heads         all but the heads from path (required)      heads               feature blocks
    Features      backbone from path, without path ImageNet   additional blocks,  backbone
                  (BACKBONE_WEIGHTS)                          heads
    Complete      backbone ImageNet (BACKBONE_WEIGHTS),       additional blocks,  –
                  path is ignored                             heads
    ============  ==========================================  ==================  ==============

    Parameters
    ----------
    learning : Learning, optional
        Construction mode, see above. The default is Learning.Inference.
    attribute : str, optional
        P-DESTRE attribute of the heads (see data.pdestre.A), required for the learning modes.
        Ignored for inference: the labels are taken from the model file. The default is None.
    path : Path, optional
        Model file in the unified format {'model': state_dict, 'labels': labels}, trained attribute models also with
        'attribute' (see modelAttribute()). For the learning modes an
        SSD301 model, e.g. NVIDIA's re-keyed one (see tools/ssd2ssd1.py). The default is env.SSD301.
    network : type, optional
        Network class. SSD300 only for inference (original model files). The default is SSD301.

    Returns
    -------
    Tuple[nn.Module, Tuple[str, ...]]
        network (on the cpu) and its labels, background excluded.

    Raises
    ------
    ValueError
        If the arguments do not fit the construction mode.
    """
    if learning == Learning.Inference:
        if path is None: raise ValueError("Inference: model file path required")
        model = torch.load(path)
        labels = tuple(model['labels'])
        ssd = network(nlabels=len(labels)+1)
        ssd.load_state_dict(model['model'])
        return ssd, labels

    if network is not SSD301: raise ValueError(f"{learning!r}: only SSD301 supported, not {network.__name__}")
    if attribute is None: raise ValueError(f"{learning!r}: attribute required")
    labels = tuple(L.labels(attribute))
    if learning == Learning.Complete: path = None

    # NOTE: the state dicts are loaded strictly into the respective submodules: a model file of another network
    # or structure fails instead of being loaded partially.
    match learning:
        case Learning.Heads:
            if path is None: raise ValueError("Heads: model file path required")
            ssd = SSD301(nlabels=len(labels)+1)
            ssd.feature_blocks.load_state_dict(_prefixed(torch.load(path)['model'], 'feature_blocks.'))
            _xavier(ssd.loc, ssd.conf)
            _freeze(ssd.feature_blocks)
        case Learning.Features | Learning.Complete:
            if path is None:
                ssd = SSD301(nlabels=len(labels)+1, backbone=ResNet(weights=BACKBONE_WEIGHTS))
            else:
                ssd = SSD301(nlabels=len(labels)+1)
                ssd.feature_blocks[0].load_state_dict(_prefixed(torch.load(path)['model'], 'feature_blocks.0.'))
            _xavier(*ssd.feature_blocks[1:], ssd.loc, ssd.conf)
            if learning == Learning.Features: _freeze(ssd.feature_blocks[0])
        case _:
            raise ValueError(f"unknown learning mode: {learning!r}")

    return ssd, labels
