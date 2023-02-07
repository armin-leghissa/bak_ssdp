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

# for debugging
#from util.visual import plotBBoxesGT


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


class _SSDCenterRandCrop(nn.Module):
    """
    Randomly crops a quadratic cutout around the center of the input image.
    The size and the position of the crop area are normally distributed arond the defined start position.
    The module tries up to imax times to catch any objects within the crop area.
    """

    def __init__(self, ymean:float=0.5, smean:int=400, ssigma:int=12):
        """
        Parameters
        ----------
        ymean : float, optional
            Relative mean vertical center position of crop area. The default is 0.5.
        smean : int, optional
            Mean crop area size in px. The default is 400.
        ssigma : int, optional
            Standard deviation of crop area in px. The default is 12.
        """
        super().__init__()
        # The factor of sigma for clamping the range of normal distribution.
        self.alpha = 4
        # Max number of trials in finding objects
        self.trials = 200
        self.ymean = ymean
        self.smean = smean
        self.ssigma = ssigma

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        f, b, c = x
        dev = f.device

        wh = torch.tensor(f.shape[-2:], device=dev).flip(0)
        s, p = torch.tensor(0), torch.tensor((0,0))
        mask = torch.tensor(True)

        smean = self.smean
        ssigma = self.ssigma
        alpha = float(self.alpha)

        i = 0
        while i < self.trials:
            # calculate s(ize), of crop area, normally distributed around smean
            s = torch.normal(mean=float(smean), std=float(ssigma), size=(1,), device=dev)
            s = s.clamp(0, wh[1]).round().to(torch.int)[0]

            # calculate p(osition) of crop area, normally distributed around pmean
            pmin = torch.zeros(2, device=dev)
            pmax = wh-s
            pmean = pmax*torch.tensor((0.5, self.ymean), device=dev)
            psigma = (pmax-pmean)/alpha
            p = torch.normal(mean=pmean, std=psigma)
            p = p.clamp(min=pmin, max=pmax).round().to(torch.int)

            # drop box coordinates which center coords are outside of crop window.
            center = b[:,:2]+(b[:,2:]-b[:,:2])/2
            cmin = p/wh
            cmax = cmin+s/wh
            mask = (center > cmin) & (center < cmax)
            mask = mask[:,0] & mask[:,1]

            if mask.count_nonzero() > 0:
                break
            else:
                i += 1
                if i%10 == 0:
                    smean += 10
                    ssigma += 2
                    alpha -= 0.125

        # crop image, boxes and classes
        f = F.crop(f, p[1], p[0], s, s)
        b = b[mask]
        c = c[mask]

        # transform box coordinates
        b *= torch.cat((wh, wh))
        b -= torch.cat((p, p))
        b /= s

        # clip boxes overlapping the crop window to get valid coords within range [0..1].
        b.clamp_(0., 1.)
        return f, b, c


class SSDCenterRandCrop(nn.Module):
    """
    Randomly crops a quadratic cutout around the center of the input image.
    The size and the position of the crop area are normally distributed arond the defined start position.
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
        f, b, c = x
        dev = f.device

        wh = torch.tensor(f.shape[-2:], device=dev).flip(0)
        s, p = torch.tensor(0), torch.tensor((0,0))
        mask = torch.tensor(True)

        # debugging
        #crops=[]

        ymeans=[0.8, 0.5, 0.2]
        loops=3
        i = 0
        m = 0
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

            # visualization of crop area
            #crop = torch.cat((p/wh, (p+s)/wh), 0)
            #crops.append(crop)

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

        # visualize crop attempts
        #plotBBoxesGT(f, torch.stack(crops, 0))

        # crop image, drop boxes and classes
        f = F.crop(f, p[1], p[0], s, s)
        b = b[mask]
        c = c[mask]

        # transform box coordinates to match crop area
        b *= torch.cat((wh, wh))
        b -= torch.cat((p, p))
        b /= s

        # clip boxes overlapping the crop window to get valid coords within range [0..1].
        b.clamp_(0., 1.)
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
            # NOTE: because of too many views of views, this complicated way is necessary.
            shape = boxes.shape
            boxes = boxes.view(-1, 4)
            x1, x2 = boxes[:,0], boxes[:,2]
            m = classes.view(-1) > 0
            # only flip valid boxes, omit dummies from padding
            x1[m], x2[m] = 1.0-x2[m], 1.0-x1[m]
            boxes = boxes.view(shape)
            frame = F.hflip(frame)
        return frame, boxes, classes


class TargetPadding(nn.Module):
    """
    Zero padding of input tensors to given max.
    This is needed for batching.
    """
    def __init__(self, max_num=40):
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
    Dataset preprocess for inference only.
    Performs the minimum required transforms crop and resize, no padding.
    """
    def __init__(self, size=(300,300), getlabels=LabelEncodeSimple(), crop=SSDCenterRandCrop()):
        super().__init__()
        self.crop = crop
        self.resize = T.Resize(size, antialias=True)
        self.getlabels = (getlabels if isinstance(getlabels, nn.Module) else LabelEncodeSimple(getlabels))

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        frame, boxes, classes = self.crop(x)
        frame = self.resize(frame)
        if self.getlabels is not None: classes = self.getlabels(classes)
        return frame, boxes, classes


class SSDTrainEvalDataPreprocess(nn.Module):
    """
    Dataset preprocess for training/evaluation.
    Performs augmentation transforms crop and resize randomly/fixed and target padding.
    It is intended for usage in dataset preprocess, before batch sampling.
    """
    def __init__(self, size=(300,300), getlabels=LabelEncodeSimple(), crop=SSDCenterRandCrop()):
        super().__init__()
        self.crop = crop
        self.resize = T.Resize(size, antialias=True)
        self.getlabels = (getlabels if isinstance(getlabels, nn.Module) else LabelEncodeSimple(getlabels))
        self.padding = TargetPadding()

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
        self.normalize=T.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD)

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
        self.noise = RandomGaussianNoise(factor=0.2, p=0.5)
        self.normalize=T.Normalize(mean=C.NORM_MEAN, std=C.NORM_STD)

    def forward(self, x:Tuple[Tensor, Tensor, Tensor]):
        x = self.convert(x)
        frame, boxes, classes = self.mirror(x)
        frame = self.jitter(frame)
        frame = self.noise(frame)
        frame = self.normalize(frame)
        return frame, boxes, classes
