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

# SSDP301 base path for path construction:
SSDP301=MODELPATH/"ssdp301.pt"

# data locations
DLPATH=Path("/home/armin/Downloads")
DATA_1TEST=DLPATH/"batch1"
DATA_2TEST=DLPATH/"batch2"

DATA_PDESTRE=DLPATH/"P-DESTRE"


def getSSDPName(attribute:str, snapshot:str):
    return f"{SSDP301.stem}_{attribute}_{snapshot}"

def getSSDPPath(attribute:str, snapshot:str):
    return SSDP301.with_stem(getSSDPName(attribute, snapshot))
