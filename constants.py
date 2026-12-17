"""
Created on Sun Jul 10 13:25:22 2022
@author: armin

Global constants utilized throughout the whole project.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


# because we utilize a pretrained (with imagenet) backbone, we use that specific parameters, for training and inference.
# we do not train the image information, just positions and classes, so we don't need our own dataset specific parameters.
# https://discuss.pytorch.org/t/how-to-preprocess-input-for-pre-trained-networks/683
NORM_MEAN=(0.485, 0.456, 0.406)
NORM_STD =(0.229, 0.224, 0.225)

# whether to enable debugging (switches off the optimization by torch.compile)
DEBUG=True
