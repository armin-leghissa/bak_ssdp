"""
Created on Tue Apr  5 18:39:06 2022
@author: armin

Utilities for visual tasks like plotting and visualisation.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import constants as C

import torch
import numpy as np
from torchvision import transforms as T
from matplotlib import pyplot as plot
from matplotlib import patches
from matplotlib import rcParams as rc


# define matplotlib defaults
rc['savefig.bbox']='tight'
rc['savefig.pad_inches']=0.0


tensor2Img = T.ToPILImage()


def ensureImage(img):
    # if we have a single tensor img with 3 channels, we must convert it first
    if isinstance(img, torch.Tensor):
        img = img.detach()
        dev = img.device
        shape = img.shape
        if len(shape) == 3:
            if shape[0] == 3:
                # RGB 3 channel image
                if img.min() < 0:
                    # denormalize
                    std = torch.tensor(C.NORM_STD, device=dev)
                    mean = torch.tensor(C.NORM_MEAN, device=dev)
                    img = (img.permute(1,2,0)*std+mean).permute(2,0,1)
                img = tensor2Img(img)
            elif shape[0] == 1:
                # greyscale with extra dim
                if img.min() < 0: img = (img*0.5+0.5).clamp(0.,1.)
                img = img.squeeze()
        elif (len(shape) == 4) and (shape[0] == 1):
            # RGB with extra dim
            img = img.squeeze()
            if img.min() < 0:
                # denormalize
                std = torch.tensor(C.NORM_STD, device=dev)
                mean = torch.tensor(C.NORM_MEAN, device=dev)
                img = (img.permute(1,2,0)*std+mean).permute(2,0,1)
            img = tensor2Img(img)

    # graymap tensor images or PIL images can be printed directly
    return img


def plotImage(img, label=None, conf=1.0, cmap=None):
    img = ensureImage(img)
    fig, ax = plot.subplots()
    if label: ax.set_title(f"{label}  ({round(conf*100)}%)")
    plot.imshow(img)
    if cmap: plot.set_cmap(cmap)
    plot.show()


def plotBatch(images, titles=None):
    fig, ax = plot.subplots(1, len(images))
    for i, img in enumerate(images):
        ax[i].imshow(ensureImage(img))
        if titles: ax[i].set_title(titles[i])

    plot.show()


def plotBBoxes(image, boxes, classes=None, confidences=None, labels=None):
    fig, ax = plot.subplots()
    image = ensureImage(image) # makes PIL-Image
    if boxes.device == torch.device('cpu'):
        boxes = boxes.clone()
    else:
        boxes = boxes.cpu()
    if classes is not None: classes = classes.cpu()
    if confidences is not None: confidences  = confidences.cpu()
    ax.imshow(image)

    for i, box in enumerate(boxes):
        x,y,w,h = box.tolist()
        rect = patches.Rectangle(
            (x,y), w, h,
            linewidth=1,
            zorder=10,
            edgecolor='#00ff00',
            facecolor='none'
        )
        ax.add_patch(rect)

        if classes is not None:
            cl = classes[i]
            if confidences is not None:
                conf = confidences[i]*100
                label = f"{labels[cl]} {conf:.0f}%"
            else:
                label = f"{labels[cl]}"
            ax.text(
                x+1, y-1, label,
                va='bottom',
                fontsize=8,
                color="white",
                bbox=dict(facecolor='green', edgecolor="none", alpha=0.4, pad=1)
            )
    plot.show()


def plotBBoxesGT(image, boxes, classes=None, confidences=None, labels=None):
    if classes is not None:
        # filter padded zero-information
        m = (classes > 0)
        classes = classes[m]
        boxes = boxes[m]
        if confidences is not None: confidences = confidences[m]
        # align indices filtering
        classes -= 1

    # make boxes absolute and convert to xywh (image: CxHxW or 1xCxHxW)
    dev = image.device
    isize = torch.tensor(image.shape[-2:], device=dev).flip(0)
    boxes[:,2:] -= boxes[:,:2] # xywh
    boxes[:,:2]*=isize
    boxes[:,2:]*=isize
    plotBBoxes(image, boxes, classes, confidences, labels)


def plotValues(xs, *ys, xlab=None, ylab=None, title=None, ylim=None, path=None):
    """
    Generic plot arbitrary number of graphs on one diagram.

    Parameters
    ----------
    xs : list
        X axis.
    *ys : list
        Tuples of graph values and labels.
    xlab : str, optional
        Label for x axis. The default is None.
    ylab : str, optional
        Label for y axis. The default is None.
    title : str, optional
        Main title. The default is None.
    ylim : Tuple[int, int], optional
        Limits for the y-axis. The default is None.
    """
    fig, ax = plot.subplots()
    for y, l in ys:
        # handle format (array, label)
        if isinstance(y, np.ndarray):
            plot.plot(xs, y, label=l)
        # handle format ((array, array), label)
        elif isinstance(y, tuple):
            yxs, yys = y
            plot.plot(yxs, yys, label=l)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    if title: ax.set_title(title)
    if ylim: plot.ylim(*ylim)
    plot.legend(loc='upper right')
    plot.grid()
    if path: plot.savefig(path)
    plot.show()


def plotTrainStats(xs, stats, labels=None, title=None, inline=False):
    """
    Print training stats for an arbitrary number of training runs.
    Each training run consists of an array of losses and accuracies against epochs.

    Parameters
    ----------
    xs : list
        Epochs on x axis.
    stats : list
        Tuples of losses and accuracies.
    labels : list, optional
        List of labels. The default is None.
    title : str, optional
        Main title. The default is None.
    inline : bool, optional
        Whether to show labels in a line or in a column. The default is False.
    """
    fig, (ax0, ax1) = plot.subplots(2, 1, sharex=True)
    for (loss, acc) in stats:
        ax0.plot(xs, loss)
        ax1.plot(xs, acc)
    ax0.set_ylabel("Loss")
    ax1.set_ylabel("Accuracy")
    ax1.set_xlabel("Epochs")
    ax0.grid()
    ax1.grid()
    if labels: ax0.legend(labels=labels, loc='upper right', ncol=(len(stats) if inline else 1))
    if title: plot.suptitle(title)
    plot.subplots_adjust(hspace=.1)
    plot.show()
