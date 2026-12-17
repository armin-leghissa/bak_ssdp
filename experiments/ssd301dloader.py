"""
Created on Fri Jun 17 10:58:27 2022
@author: armin

DataLoader test with dtrain Preprocessor and augmentation for training and inference.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

from detectors import config, defaultboxes
from data.pdestre import PDESTREImg, PDESTREVid, M, L, A
from modules import containers as C
from modules import transforms as TT
from modules.encoding import SSDEncoding0, SSDEncoding1
from modules.loss import SSDLoss
from util.visual import plotBBoxesGT
from util.timing import PTimer

from torch.utils.data import DataLoader
import torch as t



# special preprocessor for ssd dtrain (supports tuple of tensors)
ttrain = C.Sequential(
    TT.SSDFloatImage(device='cuda'),
    TT.SSDTrainPP(),
)

# prior boxes: ltrb, relative (also used for visualizing the assignments in testByRealData())
priors = defaultboxes.ltrb(**config.SSD300_Coco)

# for the original, for pedestrians not ideal box configuration, a smaller threshold performs better.
encoder0 = SSDEncoding0(priors)
encoder1 = SSDEncoding1(priors, threshold=0.45)

# NOTE: SSDEncoding1 stays eager: data dependent shapes (boolean indexing), a recompilation per batch.
encoder0 = t.compile(encoder0, dynamic=False)

loss = SSDLoss()


#detector = SSDDetector(optimized=True, modelfile=env.SSD301, network=N.SSD301())
# NOTE: PDESTREVid is currently not functional for known reasons: torchvision.io.VideoReader was removed
# (torchvision 0.29). PDESTREImg is used instead.
# dtrain = PDESTREVid(
#     env.DATA_PDESTRE,
#     transform=TT.SSDTrainEvalDataPreprocess(
#         getlabels=TT.LabelEncodeSimple(attribute=A.accessories),
#         crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)
#     ),
#     mode=M.Training,
#     split=0.7
# )
# dtest = PDESTREVid(
#     env.DATA_PDESTRE,
#     transform=TT.SSDTrainEvalDataPreprocess(
#         getlabels=TT.LabelEncodeSimple(attribute=A.accessories),
#         crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)
#     ),
#     mode=M.Testing,
#     split=0.7
# )
dtrain = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        getlabels=TT.LabelEncodeSimple(attribute=A.accessories),
        crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)
    ),
    mode=M.Training,
    split=0.7
)
dtest = PDESTREImg(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainEvalDataPreprocess(
        getlabels=TT.LabelEncodeSimple(attribute=A.accessories),
        crop=TT.SSDCenterRandCrop(smean=325, ssigma=8)
    ),
    mode=M.Testing,
    split=0.7
)
ldtrain = DataLoader(
    dataset=dtrain,
    batch_size=4,
    shuffle=False,
    pin_memory=True,
    num_workers=4
)
ldtest = DataLoader(
    dataset=dtest,
    batch_size=1,
    shuffle=False,
    pin_memory=True,
    num_workers=4
)

duration = PTimer()


def view(i):
    """
    test the augmentation pipeline.
    """
    duration.begin()
    im, b, c = dtrain[i]
    print(f"fetch image: {duration}")
    plotBBoxesGT(im, boxes=b, classes=c, labels=L.accessories)


def testBySampeData():
    # Test data for verifyin the results:
    # priors: Px4 --> 5x4
    priors = t.tensor([
        [1,1,2,3],
        [3,2,5,4],
        [4,3,6,5],
        [0,5,2,6],
        [4,5,5,7],
    ], dtype=t.float)

    # batch: BxMx4 --> 2x3x4
    batch = t.tensor([[
        [1,1.5,2,3.5],
        [3,2,5,4],
        [0,0,0,0],
    ],[
        [1,5,3,6],
        [4,4,6,6],
        [0,0,0,0],
    ]], dtype=t.float)

    labels = t.tensor([
        [1,2,0],
        [3,4,0]
    ], dtype=t.uint8)

    # test encoding using testdata
    encode = SSDEncoding0(priors)
    b,c = encode(batch, labels)
    print("Encoded:")
    print(b)
    print(c)
    print()

    # fake predicted data: Bx4xP, BxCxP
    P, B, C = 5, 2, len(L.labels('accessories'))
    bp = b.clone()
    # create one-hot data
    cp = t.zeros((B, C, P), dtype=t.float)
    # simulate different prediction
    #c1 = c.clone()
    #c1[0,4]=5
    cp.scatter_(1, c.long().unsqueeze(1), 1.0)
    # simulate different gt
    #c[0,4] =5

    # loss from fake-prediction and sample-gt:
    dist = loss(bp, cp, b, c.long())
    #dist = loss(bp, cp, bp.clone(), cp.clone())
    print(dist)


def testByRealData(encoder=encoder0):
    # test encoding using real data
    i = -1
    for out in ldtest:
        i+=1
        #if i < 18: continue
        if i == 25: break
        f, b, c = out
        # print("Image:", f.shape)
        # print("Boxes:", b.shape)
        # print("Class:", c.shape)
        # print()

        mask = (c > 0)

        # visualize boxes
        plotBBoxesGT(f, boxes=b[mask])

        # use classes as ids for debugging and reidentifying
        c[mask]=t.linspace(1,c[mask].shape[0],c[mask].shape[0], dtype=t.uint8)
        print("Input:")
        print(c[mask])
        # print()
        # print(b[mask])
        #print()
        b, c = encoder(b,c)

        # filter results for pretty printing and testing
        mask = (c > 0)

        # visualize assignments: the priors matched to any ground truth box (batch size 1).
        # NOTE: only the labels of the encoder output are used, the encoded boxes are offsets relative to the priors.
        plotBBoxesGT(f, boxes=priors[mask[0]])

        print("Output:")
        print(c[mask])
        # print()
        # print(b[mask])
        print()

def testLdTrain():
    i = -1
    for out in ldtrain:
        i+=1
        if i == 3: break
        f, b, c = out
        print("Image:", f.shape)
        print("Boxes:", b.shape)
        print("Class:", c.shape)
        print()
        b, c = encoder0(b, c)
        print("Image:", f.shape)
        print("Boxes:", b.shape)
        print("Class:", c.shape)
        print()


def main():
    testLdTrain()

if __name__=="__main__":
    main()
