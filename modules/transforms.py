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


# because we utilize a pretrained (with imagenet) backbone, we use that specific parameters, for training and inference.
# we do not train the image information, just positions and classes, so we don't need our own dataset specific parameters.
# https://discuss.pytorch.org/t/how-to-preprocess-input-for-pre-trained-networks/683
NORM_MEAN=(0.485, 0.456, 0.406)
NORM_STD =(0.229, 0.224, 0.225)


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


class RandomGaussianNoise(nn.Module):
    """
    Augmentation transformation which applies gaussian noise on given tensor.
    Application is conventional (alpha) blending, where factor=0 means no noise and factor=1 means noise only.
    """
    def __init__(self, factor=0.1, p=0.5):
        """
        Creates transform providing a noise factor.

        Parameters
        ----------
        factor : float, optional
            Value in range [0.0, 1.0]. The default is 0.1.
        """
        super().__init__()
        self.factor = factor
        self.p = p

    def forward(self, x):
        if bool(torch.rand(1)<self.p):
            f = self.factor*torch.rand(1, device=x.device)
            x = x*(1-f) + torch.rand_like(x) * f
        return x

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


class SSDRandomMirror(nn.Module):
    """
    Randomly mirror image and x-coords of boxes.
    """
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, classes = x
        if bool(torch.rand(1)<self.p):
            boxes[:,0], boxes[:,2] = 1.0-boxes[:,2], 1.0-boxes[:,0]
            frame = F.hflip(frame)
        return frame, boxes, classes


class TargetPadding(nn.Module):
    """
    Zero padding of input tensors to given max.
    This is needed for batching.
    """
    def __init__(self, max_num=32):
        super().__init__()
        self.max_num = max_num

    def forward(self, x:Tuple[Tensor, Tensor]):
        boxes, classes = x
        num, b = boxes.size()
        if classes.dim() == 2:
            c=classes.size(-1)
            cout = torch.zeros((self.max_num, c), dtype=classes.dtype, device=classes.device)
        else:
            cout = torch.zeros(self.max_num, dtype=classes.dtype, device=classes.device)
        bout = torch.zeros((self.max_num, b), dtype=boxes.dtype, device=boxes.device)
        bout[:num] = boxes[:num]
        cout[:num] = classes[:num]
        return bout, cout


class LabelEncodeSimple(nn.Module):
    """
    Label encoding simply by selecting one appropriate attribute.
    """
    def __init__(self, attribute=3):
        super().__init__()
        self.attribute = attribute

    def forward(self, x):
        """
        Parameters
        ----------
        x : ByteTensor, NxL
            All labels, for all attributes from PDESTRE dataset.

        Returns
        -------
        x : ByteTensor, N
            Labels for selected attribute only.
        """
        x = x[:,self.attribute]
        return x


class SSDInfDataPreprocess(nn.Module):
    """
    Dataset preprocess for inference.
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


class SSDEvalDataPreprocess(nn.Module):
    """
    Dataset preprocess for evaluation.
    Performs the minimum required transforms crop and resize and pads boxes.
    It is intended for usage in dataset preprocess, before batch sampling.
    """
    def __init__(self, size=(300,300)):
        super().__init__()
        self.crop = SSDBottomCenterCrop()
        self.resize = T.Resize(size, antialias=True)
        self.padding = TargetPadding()

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, classes = self.crop(x)
        frame = self.resize(frame)
        boxes, classes = self.padding((boxes, classes))
        return frame, boxes, classes


class SSDTrainDataPreprocess(nn.Module):
    """
    Dataset preprocess for training.
    Performs augmentation transforms crop and resize randomly and pads boxes.
    It is intended for usage in dataset preprocess, before batch sampling.
    """
    def __init__(self, size=(300,300), getlabels=LabelEncodeSimple()):
        super().__init__()
        self.crop = SSDBottomRandCrop()
        self.resize = T.Resize(size, antialias=True)
        self.padding = TargetPadding()
        self.getlabels = getlabels


    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, classes = self.crop(x)
        frame = self.resize(frame)
        if self.getlabels is not None: classes = self.getlabels(classes)
        boxes, classes = self.padding((boxes, classes))
        return frame, boxes, classes


class SSDEvalPP(nn.Module):
    """
    Transformations for evaluation. No augmentations needed.
    It is intended for usage on batches coming from dataloader.
    """
    def __init__(self):
        super().__init__()
        self.convert = SSDFloatImage(device='cuda')
        self.normalize=T.Normalize(mean=NORM_MEAN, std=NORM_STD)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, classes = self.convert(x)
        frame = self.normalize(frame)
        return frame, boxes, classes


class SSDTrainPP(nn.Module):
    """
    Transformations for training. Performs augmentation.
    It is intended for usage on batches coming from dataloader.
    """
    def __init__(self):
        super().__init__()
        self.convert = SSDFloatImage(device='cuda')
        self.mirror = SSDRandomMirror(p=0.5)
        # parameters taken from NVIDIA's SSDv1.1 project
        self.jitter = T.ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5, hue=0.05)
        self.noise = RandomGaussianNoise(factor=0.25, p=0.5)
        self.normalize=T.Normalize(mean=NORM_MEAN, std=NORM_STD)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        x = self.convert(x)
        frame, boxes, classes = self.mirror(x)
        frame = self.jitter(frame)
        frame = self.noise(frame)
        frame = self.normalize(frame)
        return frame, boxes, classes
