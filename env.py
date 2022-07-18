#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 16 14:41:39 2021

@author: armin
@brief: file path locations for resources.
"""

from pathlib import Path

# base path: align according your environment
BASE=Path().cwd()
MODELPATH=BASE/"models"


# model file locations
SSD300_ORIGINAL=MODELPATH/"nvidia_ssdpyt_amp_200703.pt"
SSD300=MODELPATH/"nvidia_ssd_300.pt"
SSD301=MODELPATH/"nvidia_ssd_301.pt"

# SSDP301 based models:
# version 1: unbalanced classes, unaligned prior boxes
SSDP301=MODELPATH/"ssdp301.pt"
SSDP301u0=MODELPATH/"ssdp301_unbalanced0.pt"
SSDP301u1=MODELPATH/"ssdp301_unbalanced1.pt"

# experimental models
SDD_SIMPLE=MODELPATH/"sdd_simple.pt"
SDD_AUGMENT1=MODELPATH/"sdd_augment1.pt"
SDD_AUGMENT2=MODELPATH/"sdd_augment2.pt"
SDD_FASHION1=MODELPATH/"sdd_fashion1.pt"
SDD_FASHION2=MODELPATH/"sdd_fashion2.pt"

# data locations
DLPATH=Path("/home/armin/Downloads")
DATA_NUMBERS=DLPATH/"numbers"
DATA_1TEST=DLPATH/"batch1"
DATA_2TEST=DLPATH/"batch2"

DATA_MNIST=DLPATH/"mnist"
DATA_FashionMNIST=DLPATH/"fashion"
DATA_PDESTRE=DLPATH/"P-DESTRE"
