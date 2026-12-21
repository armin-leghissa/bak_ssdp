"""
Created on Sun Jul 10 22:12:23 2022
@author: armin

Experimenting with ssd trainer.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import torch

import env

from detectors.ssd import SSDTrainer, Parameters
from data.pdestre import PDESTREImg, M
from modules import transforms as TT
from util.visual import plotValues

import numpy as np


# NOTE: the datasets deliver the labels of all attributes (no getlabels in the transform),
# the trainer selects the attribute of the respective training parameters.
dtrain = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        # smean=315, ssigma=5
        # smean=375, ssigma=25
        crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)
    ),
    size='1920',
    mode=M.Training,
    split=0.8,
)
dtest = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)
    ),
    size='1920',
    mode=M.Testing,
    split=0.8,
    # every 10th frame of all test videos: ~2k images, enough to follow the training (reported values: complete
    # test set in ssdpMetrics/validateMetrics).
    step=10,
)

# default parameters, taken from NVIDIA's base project.
# epochs = 65,
# batchsize = 32,
# milestones = (43, 54),
# learningrate = 2.6e-3,
# momentum = 0.9,
# weightdecay = 5e-4,


# parameters for complete training
params = [
    Parameters(
        attribute = 'gender',
        epochs = 3,
        batchsize = 32,
        weightdecay = 1e-2,
        lr_start = 3e-3,
    ),
    Parameters(
        attribute = 'body',
        epochs = 3,
        batchsize = 32,
        weightdecay = 1e-2,
        lr_start = 3e-3,
    ),
    Parameters(
        attribute = 'ethnicity',
        epochs = 3,
        batchsize = 32,
        weightdecay = 1e-2,
        lr_start = 3e-3,
    ),
    Parameters(
        attribute = 'accessories',
        epochs = 3,
        batchsize = 32,
        weightdecay = 1e-2,
        lr_start = 3e-3,
    ),
    # Parameters(
    #     attribute = 'action',
    #     epochs = 3,
    #     batchsize = 32,
    #     weightdecay = 1e-2,
    #     lr_start = 3e-3,
    # ),
    # Parameters(
    #     attribute = 'glasses',
    #     epochs = 3,
    #     batchsize = 32,
    #     weightdecay = 1e-2,
    #     lr_start = 3e-3,
    # ),
    # Parameters(
    #     attribute = 'haircolor',
    #     epochs = 3,
    #     batchsize = 32,
    #     weightdecay = 1e-2,
    #     lr_start = 3e-3,
    # ),
    # Parameters(
    #     attribute = 'age',
    #     epochs = 3,
    #     batchsize = 32,
    #     weightdecay = 1e-2,
    #     lr_start = 3e-3,
    # ),
]

trainer = SSDTrainer(
    trainset    = dtrain,
    testset     = dtest,
    #granularity = (20, 100),
)

def trainTest(params=params[0], name:str|None=None):
    """
    Train one model and plot its curves.

    Parameters
    ----------
    params : Parameters, optional
        Training parameters. The default is params[0].
    name : str, optional
        Name of the model (ssdp301_<name>.pt) and the plot (<name>.pdf). The default is None: str() of the parameters.
    """
    xs, tlosses, epoints, elosses, emetrics = trainer.train(params, name)

    # final evaluation values: median of the last 3 evaluations (robust against one outlier, unbiased)
    eloss = np.median(elosses[-3:])
    mAP, pAP = np.median(emetrics[-3:], axis=0)
    p = trainer.parameters

    plotValues(
        xs,
        (tlosses, f'train loss={tlosses[-1]:.2f}'),
        ((epoints, elosses), f'eval loss={eloss:.2f}'),
        xlab='batches',
        ylab='loss',
        title=f'{repr(p)}  ({trainer.duration})',
        ylim=(1.5,5),
        y2=[
            ((epoints, emetrics[:, 0]), f'mAP={mAP:.2f}'),
            ((epoints, emetrics[:, 1]), f'pAP={pAP:.2f}'),
        ],
        y2lab='AP@0.5',
        y2lim=(0, 1),
        tabular=True,
        legend='center right',
        path=env.getPlotPath(trainer.name),
        # non-blocking: the plot window opens in its own process, the next training run continues.
        block=False,
    )

def checkDatasets():
    print(f"Trainset : {len(dtrain)}")
    print(f"Testset  : {len(dtest)}")

def trainSeries(params=params):
    #torch.cuda.set_sync_debug_mode("warn")
    for p in params:
        trainTest(p)

def main():
    checkDatasets()
    #trainTest()
    trainSeries()

if __name__=="__main__":
    main()
