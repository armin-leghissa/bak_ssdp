"""
Created on Thu Apr 21 21:20:36 2022
@author: armin

Testing model summary and complexity of fully connected layer architectures.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

from torch import nn
from torchinfo import summary


net1 = nn.Sequential(
    nn.Linear(300, 84),
    nn.Linear(84, 10),
)

net3 = nn.Sequential(
    nn.Linear(300, 42),
    nn.Linear(42, 10),
)


size = (10, 1, 300)

print(summary(net1, input_size=size))
print(summary(net3, input_size=size))
