"""
Created on Sun Jul 10 22:12:23 2022
@author: armin

Experimenting with ssd trainer.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import env

from detectors.ssd import SSDTrainer, SSDParameter
from data.pdestre import PDESTREImg
from modules import transforms as TT
from modules import networks as N
from util.visual import plotValues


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
params0 = SSDParameter(
    epochs = 65,
    batchsize = 32,
    milestones = (43, 54),
    learningrate = 2.6e-3,
    momentum = 0.9,
    weightdecay = 5e-4,
)

# parameters for testing
params1 = SSDParameter(
    epochs = 4,
    batchsize = 8,
    milestones = (43, 54),
    learningrate = 1e-3,
    momentum = 0.9,
    weightdecay = 5e-4,
)

trainer = SSDTrainer(
    N.SSD301(nlabels=4),
    env.SSDP301,
    "unbalanced1",
    parameters=params1,
    trainset=dtrain,
    testset=dtest,
    optimize=True
)

def trainTest():
    losses = trainer.train()
    n, = losses.shape

    nb = len(trainer.trainloader)
    bs = trainer.parameters.batchsize
    plotValues(
        tuple(range(1,n+1)),
        (losses,f'{nb}@{bs}'),
        xlab='batches',
        ylab='loss',
        title=f'Training Loss ({trainer.parameters.epochs} epochs)'
    )


def main():
    trainTest()

if __name__=="__main__":
    main()
