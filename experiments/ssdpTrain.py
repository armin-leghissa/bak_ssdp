"""
Created on Sun Jul 10 22:12:23 2022
@author: armin

Experimenting with ssd trainer.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env

from detectors.ssd import SSDTrainer, Parameters
from data.pdestre import PDESTREImg
from modules import transforms as TT
from util.visual import plotValues

import numpy as np

trainsplit = 0.7

dtrain = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(),
    split=1-trainsplit,
    training=True
)
dtest = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        crop=TT.SSDBottomCenterCrop(cutout=0.55)
    ),
    split=trainsplit,
    testing=True
)

# default parameters, taken from NVIDIA's base project, aligned empirically.
# epochs = 65,
# batchsize = 32,
# milestones = (43, 54),
# learningrate = 2.6e-3,
# momentum = 0.9,
# weightdecay = 5e-4,

# parameters for testing heads-only training
params1 = Parameters(
    # hyper parameters
    epochs = 2,
    batchsize = 8,
    learningrate = 5e-4,
    momentum = 0.9,
    weightdecay = 5e-4,

    # training parameters
    snapshotname = '0heads',
    attribute = 'gender',
    headsonly = True,
    decayonlyweights=True,
)

# parameters for testing
params2 = Parameters(
    # hyper parameters
    epochs = 2,
    batchsize = 8,
    learningrate = 5e-4,
    momentum = 0.9,
    weightdecay = 5e-3,

    # training parameters
    snapshotname = '1feat_2c',
    attribute = 'gender',
    headsonly = False,
    decayonlyweights=False,
)

trainer = SSDTrainer(
    basepath = env.SSDP301Gender,
    trainset = dtrain,
    testset = dtest,
    optimize = True,
)

def ff(num):
    return np.format_float_scientific(num, exp_digits=1)

def trainTest():
    losses = trainer.train(params2).numpy()
    n, = losses.shape

    xs = np.array(tuple(range(1,n+1)))
    poly = np.polyfit(xs, losses, 16)
    approx = np.poly1d(poly)(xs)

    nb = len(trainer.trainloader)
    p = trainer.parameters
    plotValues(
        xs,
        (losses,f'loss {nb}@{p.batchsize}'),
        (approx, 'approx'),
        xlab='batches',
        ylab='loss',
        title=f'gender {p.snapshotname} (ep={p.epochs}, lr={ff(p.learningrate)}, dur={trainer.duration})'
    )


def main():
    trainTest()

if __name__=="__main__":
    main()
