"""
Created on Thu Jun  2 19:54:42 2022
@author: armin

Visualization of ssd300 networks.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env
from modules.networks import SSD300, SSD301
from detectors.factory import createSSD, Learning

from torchinfo import summary


ssd0, _ = createSSD(Learning.Inference, path=env.SSD300, network=SSD300)
ssd1, _ = createSSD(Learning.Inference, path=env.SSD301)

size = (1, 3, 300, 300)

print("Summary SSD300:")
print(summary(ssd0, input_size=size))
print("\n\n")
print("Summary SSD301:")
print(summary(ssd1, input_size=size))
