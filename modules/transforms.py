"""
Created on Mon Apr 25 23:28:19 2022
@author: armin

Torch modules for performing transformations.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import constants as C

from typing import Optional, Sequence, Tuple, Union

import torch
from torch import nn, Tensor
from torchvision import transforms as T
from torchvision.transforms import functional as F
# NOTE: private torchvision functions, the hsv conversion of its ColorJitter (pure tensor arithmetic)
from torchvision.transforms import _functional_tensor as FT


class ColorJitter(nn.Module):
    """
    Randomly change brightness, contrast, saturation and hue of a batch of images, BxCxHxW, in random order.

    Per image: each image gets its own factors and order (torchvision.transforms.ColorJitter: one set per call,
    same formulas and ranges). Factors and order are drawn on the device of the images and applied without python
    control flow: compatible with torch.compile, no host-device synchronization.
    Brightness, contrast and saturation are blends f*img + (1-f)*ref with different references (0, mean gray,
    gray), so each step is one blend with the reference and factor of its adjustment (f=1: identity). The hue
    shift is not a blend: the steps before its position are applied, then the hue shift, then the steps after.
    """
    def __init__(self, brightness:float=0., contrast:float=0., saturation:float=0., hue:float=0.):
        """
        Parameters
        ----------
        brightness, contrast, saturation : float, optional
            Factor range [max(0, 1-x), 1+x], 0 switches the adjustment off. The default is 0.
        hue : float, optional
            Hue shift range [-x, x], x in [0, 0.5], 0 switches the adjustment off. The default is 0.
        """
        super().__init__()
        r = lambda x: (max(0., 1.-x), 1.+x) if x > 0 else (1., 1.)
        self.ranges = (r(brightness), r(contrast), r(saturation), (-hue, hue) if hue > 0 else (0., 0.))
        self.hue = hue > 0
        lo, hi = torch.tensor(self.ranges).unbind(dim=1)
        self.register_buffer('lo', lo, persistent=False)
        self.register_buffer('span', hi - lo, persistent=False)

    def forward(self, img:Tensor) -> Tensor:
        B, dev = img.shape[0], img.device
        # per image: factors of the four adjustments (constant 1 resp. 0 if inactive), random order
        factors = self.lo.to(dev) + self.span.to(dev) * torch.rand(B, 4, device=dev)
        order = torch.rand(B, 4, device=dev).argsort(dim=1)

        # blend factor per image and step (1 for the hue step), position of the hue step
        f = torch.where(order == 3, 1., factors.gather(1, order.clamp(max=2)))
        hpos = (order == 3).int().argmax(dim=1, keepdim=True)
        steps = torch.arange(4, device=dev)

        # the hue step is at position 0..3: at most steps 0..2 precede it, steps 1..3 follow it
        img = self._blends(img, order[:, :3], torch.where(steps < hpos, f, 1.)[:, :3])
        if self.hue:
            h, s, v = FT._rgb2hsv(img).unbind(dim=-3)
            img = FT._hsv2rgb(torch.stack(((h + factors[:, 3].view(-1, 1, 1)) % 1.0, s, v), dim=-3))
        return self._blends(img, order[:, 1:], torch.where(steps > hpos, f, 1.)[:, 1:])

    @staticmethod
    def _blends(img:Tensor, order:Tensor, f:Tensor) -> Tensor:
        """Blend steps per image (order, factors: BxS; 0: brightness, 1: contrast, 2: saturation, 3: none)."""
        for k, fk in zip(order.unbind(dim=1), f.unbind(dim=1)):
            k, fk = k.view(-1, 1, 1, 1), fk.view(-1, 1, 1, 1)
            gray = _grayscale(img)
            ref = torch.where(k == 0, 0., torch.where(k == 1, gray.mean(dim=(-3, -2, -1), keepdim=True), gray))
            img = _blend(img, ref, fk)
        return img

    def __repr__(self):
        return f'{self.__class__.__name__}(ranges={self.ranges})'


def _blend(img1:Tensor, img2:Tensor, ratio:Tensor) -> Tensor:
    """Blend of two float images in [0, 1], as torchvision."""
    return (ratio * img1 + (1.0 - ratio) * img2).clamp(0, 1)


def _grayscale(img:Tensor) -> Tensor:
    """Luma of rgb images, ...x1xHxW: ITU-R BT.601 coefficients (0.2989 truncated, as torchvision)."""
    r, g, b = img.unbind(dim=-3)
    return (0.2989 * r + 0.587 * g + 0.114 * b).unsqueeze(dim=-3)


class RandomNoiseBlend(nn.Module):
    """
    Augmentation transformation which randomly blends a batch of images, BxCxHxW, with uniform noise.
    Per image, with probability p: x*(1-f) + U(0,1)*f, with a random blending weight f in [0, factor).
    The noise is uniformly distributed in [0,1) (not gaussian, not zero-mean), so the blending
    also pulls the image towards medium gray, i.e. it reduces the contrast.
    """
    def __init__(self, factor:float=0.1, p:float=0.5):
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

    def forward(self, x:Tensor) -> Tensor:
        # per image weight, 0 where not applied (no host-device synchronization)
        shape = (x.shape[0],) + (1,) * (x.dim() - 1)
        f = self.factor * torch.rand(shape, device=x.device) * (torch.rand(shape, device=x.device) < self.p)
        return x*(1-f) + torch.rand_like(x) * f

    def __repr__(self):
        return  f'{self.__class__.__name__}(factor={self.factor}, p={self.p})'


class Normalize(nn.Module):
    """
    Normalize float images, ...xCxHxW, per channel: (x - mean) / std, as torchvision.transforms.Normalize.

    Without torchvision's check of std for zeros, a data dependent branch (graph break in torch.compile).
    """
    def __init__(self, mean:Sequence[float], std:Sequence[float]):
        """
        Parameters
        ----------
        mean, std : sequence of float
            Mean and standard deviation per channel, std must not contain zeros.
        """
        super().__init__()
        assert all(v != 0 for v in std), 'std must not contain zeros'
        self.values = (tuple(mean), tuple(std))
        self.register_buffer('mean', torch.tensor(mean).view(-1, 1, 1), persistent=False)
        self.register_buffer('std', torch.tensor(std).view(-1, 1, 1), persistent=False)

    def forward(self, x:Tensor) -> Tensor:
        return (x - self.mean.to(x.device)) / self.std.to(x.device)

    def __repr__(self):
        return f'{self.__class__.__name__}(mean={self.values[0]}, std={self.values[1]})'


class FloatImage(nn.Module):
    """
    Convert an uint8 image [0,255] to a float image [0.0,1.0], on defined device.
    """
    def __init__(self, device:torch.device | str=torch.device('cpu'), expand:bool=True):
        super().__init__()
        self.device=device
        self.expand = expand

    def forward(self, x:Tensor) -> Tensor:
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
    def __init__(self, device:torch.device | str=torch.device('cpu'), expand:bool=True):
        super().__init__()
        self.convert = FloatImage(device, expand)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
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

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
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
    Randomly mirror images and x-coords of boxes, per image of the batch.
    """
    def __init__(self, p:float=0.5):
        super().__init__()
        self.p = p

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        frame, boxes, labels = x
        mirror = torch.rand(frame.shape[0], device=frame.device) < self.p
        # mirrored boxes: (1-x2, y1, 1-x1, y2); only flip valid boxes, omit dummies from padding
        flipped = torch.stack((1.0-boxes[...,2], boxes[...,1], 1.0-boxes[...,0], boxes[...,3]), dim=-1)
        boxes = torch.where((mirror.unsqueeze(-1) & (labels > 0)).unsqueeze(-1), flipped, boxes)
        frame = torch.where(mirror.view(-1, 1, 1, 1), frame.flip(-1), frame)
        return frame, boxes, labels


class TargetPadding(nn.Module):
    """
    Zero padding of input tensors to given max.
    This is needed for batching.
    NOTE: more than max_num boxes raise a RuntimeError (P-DESTRE: up to 47 per frame, crops keep fewer).
    """
    def __init__(self, max_num:int=40):
        super().__init__()
        self.max_num = max_num

    def forward(self, x:Tuple[Tensor, Tensor]) -> Tuple[Tensor, Tensor]:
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

    def forward(self, x:Tensor) -> Tensor:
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


def labelSelection(getlabels:Union[nn.Module, int, None]) -> Optional[nn.Module]:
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
    def __init__(self, size:Tuple[int, int]=(300,300), getlabels:Union[nn.Module, int, None]=None,
                 crop:Optional[nn.Module]=None):
        super().__init__()
        # own default instance (a default argument instance would be shared by all instances)
        self.crop = crop if crop is not None else SSDCenterRandCrop()
        self.resize = T.Resize(size, antialias=True)
        self.getlabels = labelSelection(getlabels)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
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
    def __init__(self, size:Tuple[int, int]=(300,300), getlabels:Union[nn.Module, int, None]=None,
                 crop:Optional[nn.Module]=None):
        super().__init__()
        # own default instance (a default argument instance would be shared by all instances)
        self.crop = crop if crop is not None else SSDCenterRandCrop()
        self.resize = T.Resize(size, antialias=True)
        self.getlabels = labelSelection(getlabels)
        self.padding = TargetPadding()

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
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
    def __init__(self, getlabels:Union[nn.Module, int, None]=None):
        super().__init__()
        self.convert = SSDFloatImage(device='cuda')
        self.getlabels = labelSelection(getlabels)
        self.normalize = Normalize(mean=C.NORM_MEAN, std=C.NORM_STD)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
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
    def __init__(self, getlabels:Union[nn.Module, int, None]=None):
        super().__init__()
        self.convert = SSDFloatImage(device='cuda')
        self.getlabels = labelSelection(getlabels)
        self.mirror = SSDRandomMirror(p=0.5)
        # parameters taken from NVIDIA's SSDv1.1 project
        self.jitter = ColorJitter(brightness=0.125, contrast=0.5, saturation=0.5, hue=0.05)
        self.noise = RandomNoiseBlend(factor=0.2, p=0.5)
        self.normalize = Normalize(mean=C.NORM_MEAN, std=C.NORM_STD)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]) -> Tuple[Tensor, Tensor, Tensor]:
        frame, boxes, labels = self.convert(x)
        if self.getlabels is not None: labels = self.getlabels(labels)
        frame, boxes, labels = self.mirror((frame, boxes, labels))
        frame = self.jitter(frame)
        frame = self.noise(frame)
        frame = self.normalize(frame)
        return frame, boxes, labels
