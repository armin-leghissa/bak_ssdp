"""
Created on Tue Mar 29 18:49:13 2022
@author: armin

Simple data sets for only retrieving images as tensors.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import os
import re

from PIL import Image
from torch import nn, jit
from torch.utils.data import Dataset

from torchvision import transforms as T
from torchvision import io


# this kind of transform is not scriptable, as well as the two inside
simpleGpuTransform = T.Compose([
    T.PILToTensor(),
    T.Lambda(lambda x: x.to('cuda')),
])

simpleCpuTransform = T.PILToTensor()

acceptedSuffixes = [
    'jpg',
    'jpeg',
    'png',
    'tiff',
    'tga',
    'bmp',
    'gif',
]


class FolderSet(Dataset):
    def __init__(self, rootdir, transform=simpleGpuTransform, ttransform=None, suffixes=acceptedSuffixes):
        self.rootdir = rootdir
        self.transform = transform

        if isinstance(ttransform, nn.Module):
            if isinstance(ttransform, jit.ScriptModule): self.ttransform = ttransform
            else: self.ttransform = jit.script(ttransform)
        else:
            self.ttransform = None

        rex = f"\\.({'|'.join(suffixes)})$"
        self.images = list(i for i in os.listdir(rootdir) if re.findall(rex, i))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, index):
        loc = os.path.join(self.rootdir, self.images[index])
        image = Image.open(loc).convert("RGB")
        image = self.transform(image)
        if self.ttransform: return self.ttransform(image)
        else: return image


class FolderSet2(Dataset):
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
