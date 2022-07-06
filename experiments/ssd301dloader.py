"""
Created on Fri Jun 17 10:58:27 2022
@author: armin
dtrainLoader test with dtrain Preprocessor and augmentation for training and inference.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

#from detectors.ssd import SSDDetector
from detectors import config, defaultboxes
from data.pdestre import P5DESTRE, L, A
from modules import transforms as TT
#from modules import networks as N
from modules.encoding import SSDEncoding0, SSDEncoding1
from modules.loss import SSDLoss
from util.visual import plotBBoxes
from util.timing import PTimer

#from torchvision import transforms as T
from torch.utils.data import DataLoader
from torch import jit
import torch as t



# special preprocessor for ssd dtrain (supports tuple of tensors)
ttrain = TT.Sequential(
    TT.SSDFloatImage(device='cuda'),
    TT.SSDTrainPP(),
)

# for the original, for pedestrians not ideal box configuration, a smaller threshold performs better.
encoder0 = SSDEncoding0(defaultboxes.ltrb(**config.SSD300_Coco))
encoder1 = SSDEncoding1(defaultboxes.ltrb(**config.SSD300_Coco), threshold=0.45)

encoder0 = jit.script(encoder0)
encoder1 = jit.script(encoder1)

loss = SSDLoss()


#detector = SSDDetector(optimized=True, modelfile=env.SSD301, network=N.SSD301())
dtrain = P5DESTRE(
    env.DATA_PDESTRE,
    transform=TT.SSDTrainDataPreprocess(),
    training=True
)
dtest = P5DESTRE(
    env.DATA_PDESTRE,
    transform=TT.SSDEvalDataPreprocess(),
    testing=True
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
    plotBBoxes(im, boxes=b, classes=c.T[A.accessories], labels=L.accessories, relative=True)


# def detect(i):
#     """
#     Run and plot samples from pdestre dtrainset.
#     """
#     duration.begin()
#     im, _, _ = dtrain[i]
#     print(f"fetch image: {duration}")
#     boxes, classes, scores, bindex = detector.run(im)
#     print(f"detections: {len(scores)}, {duration}")
#     plotBBoxes(im, boxes=boxes, classes=classes, confidences=scores, labels=detector.labels, relative=True)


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
    f,b,c = encode((None, batch, labels))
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

        # simulate labels in format BxM instead of BxMxL (accessories in this case)
        c = c[:,:,A.accessories]
        mask = (c > 0)

        # visualize boxes
        plotBBoxes(f, boxes=b[mask], relative=True)

        # use classes as ids for debugging and reidentifying
        c[mask]=t.linspace(1,c[mask].shape[0],c[mask].shape[0], dtype=t.uint8)
        print("Input:")
        print(c[mask])
        # print()
        # print(b[mask])
        #print()
        f, b, c = encoder((f,b,c))

        # filter results for pretty printing and testing
        mask = (c > 0)

        # visualize assignments
        # NOTE to make this visible, comment-out updating the priors in encoding.
        plotBBoxes(f, boxes=b[mask], relative=True)

        print("Output:")
        print(c[mask])
        # print()
        # print(b[mask])
        print()


def main():
    testBySampeData()

if __name__=="__main__":
    main()
