"""
Created on Thu Jun  2 19:54:42 2022
@author: armin

Visualization of ssd300 networks.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

from modules.networks import SSD300, SSD301

from torchinfo import summary


ssd0 = SSD300()
ssd1 = SSD301()

size = (1, 3, 300, 300)

print("Summary SSD300:")
print(summary(ssd0, input_size=size))
print("\n\n")
print("Summary SSD301:")
print(summary(ssd1, input_size=size))
