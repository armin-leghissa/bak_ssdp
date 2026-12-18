"""
Created on Tue Mar 29 18:49:13 2022
@author: armin

Simple data sets for only retrieving images as tensors.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import os
import re

from torch.utils.data import Dataset
from torchvision import io


class FolderSet(Dataset):
    """
    The images (png, jpg) of a folder as uint8 tensors, CxHxW (RGB), optionally transformed.
    Items are (image, 0) tuples, with a dummy label as torchvision datasets.
    """
    def __init__(self, rootdir, transform=None):
        self.rootdir = rootdir
        self.transform = transform

        rex = r"\.(png|jpg|jpeg)$"
        self.images = [i for i in os.listdir(rootdir) if re.findall(rex, i)]

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        loc = os.path.join(self.rootdir, self.images[index])
        image = io.read_image(loc, io.ImageReadMode.RGB)
        if self.transform: image = self.transform(image)
        return image, 0
