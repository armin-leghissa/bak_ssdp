"""
Created on Tue Jun  7 23:02:08 2022
@author: armin

Converts original ssd300v1.1 parameters to the slightly optimized variant ssd301.
NOTE: if not existent, the tool ssdUnify.py must be run on original model file first.
For details see original project pages:
* https://github.com/NVIDIA/DeepLearningExamples/tree/master/PyTorch/Detection/SSD
* https://pytorch.org/hub/nvidia_deeplearningexamples_ssd/

This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env
import torch

from torch import nn
from modules import networks as N
from detectors.factory import createSSD, Learning


# load original model as ssd300 (labels and parameters for now)
network300, labels = createSSD(Learning.Inference, path=env.SSD300, network=N.SSD300)

# save model as ssd301
feature_blocks = nn.ModuleList([network300.feature_extractor, *network300.additional_blocks.children()])
network300.add_module("feature_blocks", feature_blocks)
network300.additional_blocks = None
network300.feature_extractor = None
# new dictionary wit currently only labels and parameters
model301 = {
    'model':network300.state_dict(),
    'labels':labels,
}

torch.save(model301, env.SSD301)
