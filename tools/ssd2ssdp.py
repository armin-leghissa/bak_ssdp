"""
Created on Fri Jul  8 20:46:33 2022
@author: armin

Initializes a basic pretrained model for SSDP301 from an SSD301 model for starting transfer learning.
All but the 12 regression layers are preinitialized from the SSD301 model.
The regression layers will only be xavier initialized and have to be trained yet.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env
import torch
from modules.networks import SSD301
from data.pdestre import L


# load original ssd301
ssdp301 = SSD301()
model301 = torch.load(env.SSD301)
ssdp301.load_state_dict(model301['model'])


# convert module to ssdp301
ssdp301.nlabels=4
# TODO also align the default boxes.

# create virgin regression layers based on previously set parameters, ready for transfer learning.
ssdp301._build_regression_layers(transferlearning=True)
ssdp301._init_weights(transferlearning=True)


# save model as ssdp301
model_p301 = {
    'model' : ssdp301.state_dict(),
    'labels' : L.labels("body"),
}

torch.save(model_p301, env.SSDP301)
