"""
Created on Mon Apr 25 23:28:19 2022
@author: armin

Torch modules for performing transformations.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import constants as C

from typing import Tuple

import torch
from torch import nn, Tensor
from torchvision import transforms as T
from torchvision.transforms import functional as F


class RandomNoiseBlend(nn.Module):
    """
    Augmentation transformation which randomly blends the given tensor with uniform noise.
    With probability p: x*(1-f) + U(0,1)*f, with a random blending weight f in [0, factor).
    The noise is uniformly distributed in [0,1) (not gaussian, not zero-mean), so the blending
    also pulls the image towards medium gray, i.e. it reduces the contrast.
    """
    def __init__(self, factor=0.1, p=0.5):
        """
        Parameters
        ----------
        factor : float, optional
            Maximum blending weight in range [0.0, 1.0]: 0 means no noise, 1 means up to noise only.
            The default is 0.1.
        p : float, optional
            Probability of applying the noise. The default is 0.5.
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
        return  f'{self.__class__.__name__}(factor={self.factor}, p={self.p})'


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
            x = x.to(dtype=torch.float, device=self.device)/255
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
        f, b, l = x
        f = self.convert(f)
        b = b.to(self.convert.device)
        l = l.to(self.convert.device)
        return f, b, l


class SSDCenterRandCrop(nn.Module):
    """
    Randomly crops a quadratic cutout around the center of the input image.
    The size and the position of the crop area are normally distributed around the defined start position.
    The module tries up to imax times to catch any objects within the crop area.
    """

    def __init__(self, smean:int=390, ssigma:int=30):
        """
        Parameters
        ----------
        smean : int, optional
            Mean crop area size in px. The default is 390.
        ssigma : int, optional
            Standard deviation of crop area in px. The default is 30.
        """
        super().__init__()
        # The factor of sigma for clamping the range of normal distribution.
        self.alpha = 3
        self.smean = smean
        self.ssigma = ssigma

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        f, b, l = x
        dev = f.device

        wh = torch.tensor(f.shape[-2:], device=dev).flip(0)
        s, p = torch.tensor(0, device=dev), torch.tensor((0,0), device=dev)
        mask = torch.tensor(True, device=dev)

        ymeans=[0.8, 0.5, 0.2]
        loops, i, m = 3, 0, 0
        while m < len(ymeans)*loops:
            # calculate s(ize), of crop area, normally distributed around smean
            s = torch.normal(mean=float(self.smean), std=float(self.ssigma), size=(1,), device=dev)
            s = s.clamp(0, wh[1]).round().to(torch.int)[0]

            # calculate p(osition) of crop area, normally distributed around pmean
            pmin = torch.zeros(2, device=dev)
            pmax = wh-s
            pmean = pmax*torch.tensor((0.5, ymeans[m%loops]), device=dev)
            psigma = (pmax-pmean)/float(self.alpha)
            p = torch.normal(mean=pmean, std=psigma)
            p = p.clamp(min=pmin, max=pmax).round().to(torch.int)

            # filter boxes where padded lt and rb are outside of crop window.
            factor=0.3
            pad = (b[:,2:]-b[:,:2])*factor
            lt  = b[:,:2]+pad
            rb  = b[:,2:]-pad
            cmin = p/wh
            cmax = cmin+s/wh
            mask = (lt > cmin) & (lt < cmax) & (rb > cmin) & (rb < cmax)
            mask = mask[:,0] & mask[:,1]

            # stop if valid boxes, else try another crop position
            if mask.count_nonzero() > 0:
                break
            else:
                i += 1
                if i % 15 == 0: m += 1

        # crop image, drop boxes and labels
        f = F.crop(f, p[1], p[0], s, s)
        b = b[mask]
        l = l[mask]

        # transform box coordinates to match crop area
        b *= torch.cat((wh, wh))
        b -= torch.cat((p, p))
        b /= s

        # clip boxes overlapping the crop window to get valid coords within range [0..1].
        b.clamp_(0., 1.)
        return f, b, l


class SSDRandomMirror(nn.Module):
    """
    Randomly mirror image and x-coords of boxes.
    """
    def __init__(self, p=0.5):
        super().__init__()
        self.p = p

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, labels = x
        if bool(torch.rand(1)<self.p):
            # NOTE: because of too many views of views, this complicated way is necessary.
            shape = boxes.shape
            boxes = boxes.view(-1, 4)
            x1, x2 = boxes[:,0], boxes[:,2]
            m = labels.view(-1) > 0
            # only flip valid boxes, omit dummies from padding
            x1[m], x2[m] = 1.0-x2[m], 1.0-x1[m]
            boxes = boxes.view(shape)
            frame = F.hflip(frame)
        return frame, boxes, labels


class TargetPadding(nn.Module):
    """
    Zero padding of input tensors to given max.
    This is needed for batching.
    NOTE: more than max_num boxes raise a RuntimeError (P-DESTRE: up to 47 per frame, crops keep fewer).
    """
    def __init__(self, max_num=40):
        super().__init__()
        self.max_num = max_num

    def forward(self, x:Tuple[Tensor, Tensor]):
        boxes, labels = x
        num, b = boxes.size()
        if labels.dim() == 2:
            l = labels.size(-1)
            lout = torch.zeros((self.max_num, l), dtype=labels.dtype, device=labels.device)
        else:
            lout = torch.zeros(self.max_num, dtype=labels.dtype, device=labels.device)
        bout = torch.zeros((self.max_num, b), dtype=boxes.dtype, device=boxes.device)
        bout[:num] = boxes[:num]
        lout[:num] = labels[:num]
        return bout, lout


class LabelEncodeSimple(nn.Module):
    """
    Label encoding simply by selecting one appropriate attribute.
    """
    def __init__(self, attribute:int):
        """
        Parameters
        ----------
        attribute : int
            Index of the attribute to select, see data.pdestre.A.
        """
        super().__init__()
        self.attribute = attribute

    def forward(self, x):
        """
        Parameters
        ----------
        x : ByteTensor, ...xL
            All labels, for all attributes from PDESTRE dataset: NxL (one frame) or BxMxL (batch).

        Returns
        -------
        x : ByteTensor, ...
            Labels for selected attribute only: N or BxM.
        """
        x = x[..., self.attribute]
        return x


def labelSelection(getlabels):
    """
    Create the label selection module for the preprocessors.

    Parameters
    ----------
    getlabels : nn.Module, int or None
        Label selection module, or attribute index for LabelEncodeSimple,
        or None for keeping the labels of all attributes.

    Returns
    -------
    nn.Module or None
        Label selection module, None for keeping all attributes.
    """
    return LabelEncodeSimple(getlabels) if isinstance(getlabels, int) else getlabels


class SSDInfDataPreprocess(nn.Module):
    """
    Dataset preprocess for inference only.
    Performs the minimum required transforms crop and resize, no padding.
    getlabels selects the attribute (module or attribute index); None keeps the labels of all attributes.
    """
    def __init__(self, size=(300,300), getlabels=None, crop=None):
        super().__init__()
        # own default instance (a default argument instance would be shared by all instances)
        self.crop = crop if crop is not None else SSDCenterRandCrop()
        self.resize = T.Resize(size, antialias=True)
        self.getlabels = labelSelection(getlabels)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, labels = self.crop(x)
        frame = self.resize(frame)
        if self.getlabels is not None: labels = self.getlabels(labels)
        return frame, boxes, labels


class SSDTrainEvalDataPreprocess(nn.Module):
    """
    Dataset preprocess for training/evaluation.
    Performs augmentation transforms crop and resize randomly/fixed and target padding.
    It is intended for usage in dataset preprocess, before batch sampling.
    getlabels selects the attribute (module or attribute index); None keeps the labels of all attributes.
    NOTE: for SSDTrainer keep getlabels=None, the trainer selects the attribute of the training parameters.
    """
    def __init__(self, size=(300,300), getlabels=None, crop=None):
        super().__init__()
        # own default instance (a default argument instance would be shared by all instances)
        self.crop = crop if crop is not None else SSDCenterRandCrop()
        self.resize = T.Resize(size, antialias=True)
        self.getlabels = labelSelection(getlabels)
        self.padding = TargetPadding()

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, labels = self.crop(x)
        frame = self.resize(frame)
        if self.getlabels is not None: labels = self.getlabels(labels)
        boxes, labels = self.padding((boxes, labels))
        return frame, boxes, labels


class SSDEvalPP(nn.Module):
    """
    Transformations for evaluation. No augmentations needed.
    It is intended for usage on batches coming from dataloader.
    getlabels selects the attribute (module or attribute index); None keeps the labels as they are.
    """
    def __init__(self, getlabels=None):
        super().__init__()
        self.convert = SSDFloatImage(device='cuda')
        self.getlabels = labelSelection(getlabels)
        self.normalize=T.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, labels = self.convert(x)
        if self.getlabels is not None: labels = self.getlabels(labels)
        frame = self.normalize(frame)
        return frame, boxes, labels


class SSDTrainPP(nn.Module):
    """
    Transformations for training. Performs augmentation.
    It is intended for usage on batches coming from dataloader.
    getlabels selects the attribute (module or attribute index); None keeps the labels as they are.
    """
    def __init__(self, getlabels=None):
        super().__init__()
        self.convert = SSDFloatImage(device='cuda')
        self.getlabels = labelSelection(getlabels)
        self.mirror = SSDRandomMirror(p=0.5)
        # parameters taken from NVIDIA's SSDv1.1 project
        self.jitter = T.ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5, hue=0.05)
        self.noise = RandomNoiseBlend(factor=0.2, p=0.5)
        self.normalize=T.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, labels = self.convert(x)
        if self.getlabels is not None: labels = self.getlabels(labels)
        frame, boxes, labels = self.mirror((frame, boxes, labels))
        frame = self.jitter(frame)
        frame = self.noise(frame)
        frame = self.normalize(frame)
        return frame, boxes, labels
