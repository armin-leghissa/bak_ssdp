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
        # ymean=0.7, smean=315, ssigma=9
        crop=TT.SSDCenterRandCrop(ymean=0.8, smean=300, ssigma=0)
    ),
    size='1536',
    mode=M.Training,
    split=0.8,
    #split=0.4,
)
dtest = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        crop=TT.SSDCenterRandCrop(ymean=0.8, smean=300, ssigma=0)
    ),
    size='1536',
    mode=M.Testing,
    #split=0.8,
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
        batchsize = 10,
        learningrate = 4e-3,
        weightdecay = 5e-4,
        snapshotname = '10b4l5w',
        attribute = 'gender',
        headsonly = False,
    ),
    Parameters(
        epochs = 1,
        batchsize = 12,
        learningrate = 5e-3,
        weightdecay = 5e-4,
        snapshotname = '12b5l5w',
        attribute = 'gender',
        headsonly = False,
    ),
    Parameters(
        epochs = 1,
        batchsize = 10,
        learningrate = 4e-3,
        weightdecay = 5e-4,
        snapshotname = '10b4l5w',
        attribute = 'height',
        headsonly = False,
    ),
    Parameters(
        epochs = 1,
        batchsize = 12,
        learningrate = 5e-3,
        weightdecay = 5e-4,
        snapshotname = '12b5l5w',
        attribute = 'height',
        headsonly = False,
    ),
    Parameters(
        epochs = 1,
        batchsize = 10,
        learningrate = 4e-3,
        weightdecay = 5e-4,
        snapshotname = '10b4l5w',
        attribute = 'body',
        headsonly = False,
    ),
    Parameters(
        epochs = 1,
        batchsize = 12,
        learningrate = 5e-3,
        weightdecay = 5e-4,
        snapshotname = '12b5l5w',
        attribute = 'body',
        headsonly = False,
    ),
    Parameters(
        epochs = 1,
        batchsize = 10,
        learningrate = 4e-3,
        weightdecay = 5e-4,
        snapshotname = '10b4l5w',
        attribute = 'ethnicity',
        headsonly = False,
    ),
    Parameters(
        epochs = 1,
        batchsize = 12,
        learningrate = 5e-3,
        weightdecay = 5e-4,
        snapshotname = '12b5l5w',
        attribute = 'ethnicity',
        headsonly = False,
    )
]

trainer = SSDTrainer(
    basepath = env.SSDP301,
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

    # final evaluation loss:
    # calculate median of last 3 elosses to remove outliers:
    eloss = np.median(elosses[-3:])

    n, = tlosses.shape
    xs = xs=np.array(tuple(range(n)))*50
    poly = np.polyfit(xs, tlosses, 5)
    approx = np.poly1d(poly)(xs)

    nb = len(trainer.trainloader)
    p = trainer.parameters
    name = f"{p.attribute}_{p.snapshotname}"
    plotValues(
        xs,
        (tlosses,f'train {p.epochs}x{nb}@{p.batchsize:02d}'),
        (approx, 'train approx.'),
        (elosses, f'eval loss={eloss:.2f}'),
        xlab='batches',
        ylab='loss',
        title=f'{name}: b={p.batchsize:02d}, l={ff(p.learningrate)}, w={ff(p.weightdecay)}  ({trainer.duration})',
        ylim=(2,12),
        path=env.PLOT_ATTR/f"{name}.png"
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
