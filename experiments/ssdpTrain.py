"""
Created on Sun Jul 10 22:12:23 2022
@author: armin

Experimenting with ssd trainer.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env

from detectors.ssd import SSDTrainer, Parameters
from data.pdestre import PDESTREImg, M
from modules import transforms as TT
from util.visual import plotValues

import numpy as np


dtrain = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        crop=TT.SSDCenterRandCrop(ymean=0.7, smean=315, ssigma=9)
    ),
    mode=M.Training,
    split=0.8,
    #split=0.4,
)
dtest = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        crop=TT.SSDCenterRandCrop(ymean=0.7, smean=315, ssigma=9)
    ),
    mode=M.Testing,
    #split=0.8,
    split=0.95, # ~5k images, shuffled, so suitable sample.
)

# default parameters, taken from NVIDIA's base project.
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
    weightdecay = 5e-4,

    # training parameters
    snapshotname = '0heads',
    attribute = 'gender',
    headsonly = True,
    decayonlyweights=True,
)

# parameters for testing complete training
params2 = Parameters(
    # hyper parameters
    epochs = 2,
    batchsize = 8,
    #learningrate = 7e-4,
    learningrate = 1e-3,
    weightdecay = 5e-4,

    # training parameters
    snapshotname = '1feat_2a',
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
    n = np.format_float_scientific(num, exp_digits=1)
    n = n.replace('.e-', 'm')
    n = n.replace('e-', 'm')
    return n

def trainTest(params=params[0]):
    tlosses, elosses = trainer.train(params)
    tlosses = tlosses.numpy()
    elosses = elosses.numpy()

    n, = tlosses.shape
    xs = xs=np.array(tuple(range(n)))*50
    poly = np.polyfit(xs, tlosses, 10)
    approx = np.poly1d(poly)(xs)

    nb = len(trainer.trainloader)
    p = trainer.parameters
    plotValues(
        xs,
        (tlosses,f'train {nb}@{p.batchsize}'),
        (approx, 'approx'),
        (elosses, f'eval loss={elosses[-1]:.2f}'),
        xlab='batches',
        ylab='loss',
        title=f'gender_{p.snapshotname}: ep={p.epochs}, lr={ff(p.learningrate)}, wd={ff(p.weightdecay)}, dur={trainer.duration}'
    )

def checkDatasets():
    print(f"Trainset : {len(dtrain)}")
    print(f"Testset  : {len(dtest)}")

def trainSeries(params=params):
    for p in params:
        trainTest(p)

def main():
    checkDatasets()
    #trainTest()
    trainSeries()

if __name__=="__main__":
    main()
