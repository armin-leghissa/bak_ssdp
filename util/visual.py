"""
Created on Tue Apr  5 18:39:06 2022
@author: armin

Utilities for visual tasks like plotting and visualisation.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import constants as C

import multiprocessing as mp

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


def _drawGraphs(ax, xs, ys, first=0, markers=None, **kwargs):
    """
    Draw graphs of format (array, label) or ((array, array), label), colors continued from index first.
    markers: points (x, y) per graph, in the order of ys (None: no marker), drawn in the color of the graph.
    """
    for i, (x, y) in enumerate(markers or (), start=first):
        if x is not None: ax.plot(x, y, 'o', color=f'C{i}', zorder=3)
    for i, (y, l) in enumerate(ys, start=first):
        # handle format (array, label)
        if isinstance(y, np.ndarray):
            ax.plot(xs, y, label=l, color=f'C{i}', **kwargs)
        # handle format ((array, array), label)
        elif isinstance(y, tuple):
            yxs, yys = y
            ax.plot(yxs, yys, label=l, color=f'C{i}', **kwargs)


def _tabulate(labels):
    """Align labels of the form 'name=value' as table: names left, values right aligned (monospace font)."""
    parts = [l.rpartition('=') for l in labels]
    wn = max((len(n) for n, sep, _ in parts if sep), default=0)
    wv = max((len(v) for _, sep, v in parts if sep), default=0)
    return [f"{n:<{wn}} {v:>{wv}}" if sep else v for n, sep, v in parts]


def _drawValues(xs, *ys, xlab=None, ylab=None, title=None, ylim=None, y2=None, y2lab=None, y2lim=None,
                legend='best', tabular=False, markers=None):
    """
    Draw an arbitrary number of graphs on one diagram, optionally with a secondary y-axis, see plotValues().

    Returns
    -------
    matplotlib.figure.Figure
        The drawn figure.
    """
    fig, ax = plot.subplots()
    _drawGraphs(ax, xs, ys, markers=markers)
    if xlab: ax.set_xlabel(xlab)
    if ylab: ax.set_ylabel(ylab)
    if title:
        ax.set_title(title)
        fig.canvas.manager.set_window_title(title)
    if ylim: ax.set_ylim(*ylim)
    ax.grid()

    handles, labels = ax.get_legend_handles_labels()
    lax = ax
    if y2:
        # secondary axis on the right, one common legend
        lax = ax2 = ax.twinx()
        _drawGraphs(ax2, xs, y2, first=len(ys))
        if y2lab: ax2.set_ylabel(y2lab)
        if y2lim: ax2.set_ylim(*y2lim)
        h2, l2 = ax2.get_legend_handles_labels()
        handles, labels = handles + h2, labels + l2
    if tabular:
        lax.legend(handles, _tabulate(labels), loc=legend, prop={'family': 'monospace'})
    else:
        lax.legend(handles, labels, loc=legend)
    return fig


def _showValues(xs, *ys, **kwargs):
    # process target for plotValues(block=False): draw again and show (blocks this process only).
    _drawValues(xs, *ys, **kwargs)
    plot.show()


def plotValues(xs, *ys, xlab=None, ylab=None, title=None, ylim=None, y2=None, y2lab=None, y2lim=None,
               legend='best', tabular=False, markers=None, path=None, block=True):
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
    y2 : list, optional
        Tuples of graph values and labels (as ys) for a secondary y-axis on the right.
        The default is None.
    y2lab : str, optional
        Label for the secondary y-axis. The default is None.
    y2lim : Tuple[float, float], optional
        Limits for the secondary y-axis. The default is None.
    legend : str, optional
        Location of the legend, see matplotlib.pyplot.legend (loc). The default is 'best' (matplotlib: least
        overlap with the data).
    tabular : bool, optional
        Align labels of the form 'name=value' as table (monospace font). The default is False.
    markers : list, optional
        Points (x, y) to mark on the graphs of ys, one per graph in the same order and color, (None, None) for
        no marker; e.g. an operating point. The default is None.
    path : pathlib.Path or str, optional
        File for saving the plot (e.g. pdf), saved before showing. The default is None.
    block : bool, optional
        True: show the plot in this process and block until its window is closed.
        False: show the plot in a separate process and return immediately; the window stays fully
        interactive, the caller continues (e.g. with the next training run). The process is not
        daemonic, so the calling script waits for its windows to be closed when it exits.
        The default is True.

    NOTE: with block=False the new process is started with the default start method (forkserver since
    Python 3.14): the arguments are pickled and the caller's main module is imported again,
    so its actual work must be guarded by `if __name__ == "__main__"`.
    """
    kwargs = dict(xlab=xlab, ylab=ylab, title=title, ylim=ylim, y2=y2, y2lab=y2lab, y2lim=y2lim,
                  legend=legend, tabular=tabular, markers=markers)
    fig = _drawValues(xs, *ys, **kwargs)
    if path: fig.savefig(path)

    if block:
        plot.show()
    else:
        plot.close(fig)
        mp.Process(target=_showValues, args=(xs, *ys), kwargs=kwargs).start()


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
