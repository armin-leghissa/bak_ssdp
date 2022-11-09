"""
Created on Sat Oct 16 14:41:39 2021
@author: armin

File path locations for resources.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

from pathlib import Path

# base path: align according your environment
BASE=Path().cwd()
MODELPATH=BASE/"models"


# original SSD models
SSD300_ORIGINAL=MODELPATH/"nvidia_ssdpyt_amp_200703.pt"
SSD300=MODELPATH/"nvidia_ssd_300.pt"
SSD301=MODELPATH/"nvidia_ssd_301.pt"


# SSDP301 based models:

# base model names for transer learning
SSDP301Body=MODELPATH/"ssdp301body.pt"
SSDP301Gender=MODELPATH/"ssdp301gender.pt"

# concrete trained ssdp models


# data locations
DLPATH=Path("/home/armin/Downloads")
DATA_1TEST=DLPATH/"batch1"
DATA_2TEST=DLPATH/"batch2"

DATA_PDESTRE=DLPATH/"P-DESTRE"
