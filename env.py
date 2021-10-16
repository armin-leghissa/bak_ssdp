#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Oct 16 14:41:39 2021

@author: armin
@brief: file path locations for resources.
"""

from pathlib import Path

BASE=Path().cwd()

# model file locations
MODELPATH=BASE/"models"
SSD300_ORIGINAL=MODELPATH/"nvidia_ssdpyt_amp_200703.pt"
SSD300_TEST=MODELPATH/"nvidia_ssd_testing.pt"
SSD300_PEDESTRIAN=MODELPATH/"nvidia_ssd_pedestrian.pt"

# test data locations
DLPATH=Path("/home/armin/Downloads")
TEST_DATA1=DLPATH/"batch1"
TEST_DATA2=DLPATH/"batch2"
