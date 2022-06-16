"""
Created on Mon Apr 25 23:28:19 2022
@author: armin

Torch modules for performing transformations.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


from typing import Tuple

import torch
from torch import nn, Tensor
from torchvision import transforms as T
from torchvision.transforms import functional as F


class Sequential(nn.Sequential):
    """
    Sequential which supports a 3-tuple of tensors as input.
    The nn.Sequential isn't able to correctly infer the input type.
    See: https://github.com/pytorch/pytorch/issues/19808#
    """
    def forward(self, inputs:Tuple[Tensor, Tensor, Tensor]):
        for module in self.children():
            inputs = module(inputs)
        return inputs


class GaussianNoise(nn.Module):
    """
    Augmentation transformation which applies gaussian noise on given tensor.
    Application is conventional (alpha) blending, where factor=0 means no noise and factor=1 means noise only.
    """
    def __init__(self, factor=0.1):
        """
        Creates transform providing a noise factor.

        Parameters
        ----------
        factor : float, optional
            Value in range [0.0, 1.0]. The default is 0.1.
        """
        super().__init__()
        self.factor = factor

    def forward(self, x):
        return x*(1-self.factor) + torch.rand_like(x) * self.factor

    def __repr__(self):
        return  f'{self.__class__.__name__}(factor={self.factor})'


class FloatImage(nn.Module):
    """
    Convert an uint8 image [0,255] to a float image [0.0,1.0], on defined device.
    """
    def __init__(self, device=torch.device('cpu'), expand=True):
        super().__init__()
        self.device=device
        self.expand = expand

    def forward(self, x):
        if x.dtype == torch.uint8:
            x = x.to(dtype=torch.float, device=self.device)/256
        else:
            x = x.to(dtype=torch.float, device=self.device)

        if self.expand and len(x.shape) == 3:
            x = x.unsqueeze(0)

        return x


class SSDFloatImage(nn.Module):
    """
    Convert an uint8 image [0,255] to a float image [0.0,1.0].
    Along the other input tensors it is ensured to be on defined device.
    """
    def __init__(self, device=torch.device('cpu'), expand=True):
        super().__init__()
        self.convert = FloatImage(device, expand)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        f, b, c = x
        f = self.convert(f)
        b = b.to(self.convert.device)
        c = c.to(self.convert.device)
        return f, b, c


class BottomCenterCrop(nn.Module):
    """
    Cropss a quadratic cutout at the bottom center of the original image.
    In most pedestrian images, at the top is just sky and therefore there's no pedestrian.
    """
    def __init__(self, cutout=0.8):
        """
        Parameters
        ----------
        cutout : float, optional
            Height percentage of the original image. The default is 0.8.
        """
        super().__init__()
        self.cutout = cutout

    def forward(self, x):
        h, w = x.shape[-2:]
        s = int(self.cutout * h)
        l=(w-s)//2
        t=h-s
        x = F.crop(x, t, l, s, s)
        return x


class SSDBottomCenterCrop(nn.Module):
    """
    Cropss a quadratic cutout at the bottom center of the original image.
    In most pedestrian images, at the top is just sky and therefore there's no pedestrian.
    """
    def __init__(self, cutout=0.8):
        """
        Parameters
        ----------
        cutout : float, optional
            Height percentage of the original image. The default is 0.8.
        """
        super().__init__()
        self.cutout = cutout

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        f, b, c = x
        h, w = f.shape[-2:]
        s = int(self.cutout * h)
        l=(w-s)//2
        t=h-s

        # crop image
        f = F.crop(f, t, l, s, s)

        # drop box coordinates where center coords are apart from crop window.
        center = b[:,:2]+(b[:,2:]-b[:,:2])/2
        cmin = torch.tensor((l/w, t/h), dtype=torch.float, device=f.device)
        cmax = torch.tensor(((l+s)/w, 1.0), dtype=torch.float, device=f.device)
        mask = (center >= cmin) & (center < cmax)
        mask = mask[:,0] & mask[:,1]
        b=b[mask]
        c=c[mask]

        # transform box coordinates
        b*=torch.tensor((w, h, w, h), dtype=torch.float, device=f.device)
        b-=torch.tensor((l, t, l, t), dtype=torch.float, device=f.device)
        b/=s

        return f, b, c


class SSDBottomRandCrop(nn.Module):
    """
    Crops a quadratic cutout at the bottom of the original image.
    The random cutout position is normally distributed around the center.
    In most pedestrian images, at the top is just sky and therefore there's no pedestrian.
    """
    def __init__(self, minsize=300, lsigma=40, tsigma=20):
        """
        Parameters
        ----------
        minsize : int, optional
            Minimum crop size. The default is 300.
        lsigma : int, optional
            Standard deviation for left margin (px). The default is 40.
        tsigma : int, optional
            Standard deviation for top margin (px). The default is 20.
        """
        super().__init__()
        self.minsize = minsize
        self.lsigma = lsigma
        self.tsigma = tsigma

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        f, b, c = x
        h, w = f.shape[-2:]

        # calculate t(op), so crop size normally distributed between minsize and imageh
        tmax=h-self.minsize
        tmean = tmax/2
        t=torch.normal(mean=tmean, std=float(self.tsigma), size=(1,))
        t=int(t.clamp(0, tmax).round())
        s = h-t

        # calculate l(eft), so crop position normally distributed around center
        lmax=w-s
        lmean=lmax/2
        l=torch.normal(mean=lmean, std=float(self.lsigma), size=(1,))
        l=int(l.clamp(0, lmax).round())

        # crop image
        f = F.crop(f, t, l, s, s)

        # drop box coordinates where center coords are apart from crop window.
        center = b[:,:2]+(b[:,2:]-b[:,:2])/2
        cmin = torch.tensor((l/w, t/h), dtype=torch.float, device=f.device)
        cmax = torch.tensor(((l+s)/w, 1.0), dtype=torch.float, device=f.device)
        mask = (center >= cmin) & (center < cmax)
        mask = mask[:,0] & mask[:,1]
        b=b[mask]
        c=c[mask]

        # transform box coordinates
        b*=torch.tensor((w, h, w, h), dtype=torch.float, device=f.device)
        b-=torch.tensor((l, t, l, t), dtype=torch.float, device=f.device)
        b/=s

        return f, b, c


class SSDDataPreprocess(nn.Module):
    """
    Dataset preprocess for SSD.
    Performs the minimum required transforms crop and resize.
    """
    def __init__(self, size=(300,300)):
        super().__init__()
        self.crop = SSDBottomCenterCrop()
        self.resize = T.Resize(size, antialias=True)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, classes = self.crop(x)
        frame = self.resize(frame)
        return frame, boxes, classes


class TrainDataPreprocess(nn.Module):
    """
    Dataset preprocess for training.
    Performs the minimum required transforms crop and resize.
    """
    def __init__(self, size=(300,300)):
        super().__init__()
        self.crop = SSDBottomRandCrop()
        self.resize = T.Resize(size, antialias=True)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, classes = self.crop(x)
        frame = self.resize(frame)
        return frame, boxes, classes
