"""
Created on Sat Oct 16 14:41:39 2021
@author: armin

File path locations for resources.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

from pathlib import Path

# base path: align according your environment
BASE=Path().cwd()
HOME=Path.home()
MODELPATH=BASE/"models"

# original SSD models
SSD300_ORIGINAL=MODELPATH/"nvidia_ssdpyt_amp_200703.pt"
SSD300=MODELPATH/"nvidia_ssd_300.pt"
SSD301=MODELPATH/"nvidia_ssd_301.pt"

# SSDP301 base path for path construction:
SSDP301=MODELPATH/"ssdp301.pt"

# data locations
DATA=HOME/"Entwicklung/datasets"
DATA_TRAFFIC=DATA/"TestTraffic"
DATA_SSD300=DATA/"TestSSD300"
DATA_PDESTRE=DATA/"P-DESTRE"

# plot locations
PLOT_BASE=HOME/"Nextcloud/uni/diplom/arbeit/gfx"
PLOT_ATTR=PLOT_BASE/"attr"


def getSSDPName(attribute:str, snapshot:str):
    return f"{SSDP301.stem}_{attribute}_{snapshot}"

def getSSDPPath(attribute:str, snapshot:str):
    return SSDP301.with_stem(getSSDPName(attribute, snapshot))
