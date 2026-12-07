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
    #split=0.08,
    split=0.8,
)
dtest = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)
    ),
    size='1920',
    mode=M.Testing,
    #split=0.99,
    split=0.985, # ~1.5k images, shuffled -> representative sample.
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
        epochs = 1,
        batchsize = 8,
        learningrate = 3e-3,
        weightdecay = 5e-4,
        attribute = 'gender',
    ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'gender',
    # ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 12,
    #     learningrate = 5e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'gender',
    # ),
    ########################################
    Parameters(
        epochs = 1,
        batchsize = 8,
        learningrate = 3e-3,
        weightdecay = 5e-4,
        attribute = 'body',
    ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'body',
    # ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 12,
    #     learningrate = 5e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'body',
    # ),
    ########################################
    Parameters(
        epochs = 1,
        batchsize = 8,
        learningrate = 3e-3,
        weightdecay = 5e-4,
        attribute = 'ethnicity',
    ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'ethnicity',
    # ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 12,
    #     learningrate = 5e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'ethnicity',
    # ),
    #########################################
    # Parameters(
    #     epochs = 2,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'accessories',
    # ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'action',
    # ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'glasses',
    # ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'haircolor',
    # ),
    # Parameters(
    #     epochs = 1,
    #     batchsize = 10,
    #     learningrate = 4e-3,
    #     weightdecay = 5e-4,
    #     attribute = 'age',
    # ),
]

trainer = SSDTrainer(
    basepath    = env.SSDP301,
    trainset    = dtrain,
    testset     = dtest,
    #granularity = (20, 100),
)

def trainTest(params=params[0]):
    xs, tlosses, tapprox, epoints, elosses = trainer.train(params)

    # final evaluation loss: min of last 3 elosses to remove outliers:
    eloss = np.min(elosses[-3:])
    nb = len(trainer.trainloader)
    p = trainer.parameters

    plotValues(
        xs,
        (tlosses,f'train {p.epochs}x{nb}@{p.batchsize:02d}'),
        (tapprox, 'train approx.'),
        ((epoints, elosses), f'eval loss={eloss:.2f}'),
        xlab='batches',
        ylab='loss',
        title=f'{repr(p)}  ({trainer.duration})',
        ylim=(1,12),
        path=env.PLOT_ATTR/f"{p}.pdf",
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
