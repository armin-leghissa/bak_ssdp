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


def getSSDPName(snapshot:str):
    """
    Name of a trained SSDP301 model, as created by SSDTrainer.save().

    Parameters
    ----------
    snapshot : str
        Snapshot name, i.e. str() of the training Parameters, e.g. 'f_gender_e1-b08-l3m3-w5m4'.

    Returns
    -------
    str
        Model name without suffix, e.g. 'ssdp301_f_gender_e1-b08-l3m3-w5m4'.
    """
    return f"{SSDP301.stem}_{snapshot}"

def getSSDPPath(snapshot:str):
    """
    Path of a trained SSDP301 model, as created by SSDTrainer.save().

    Parameters
    ----------
    snapshot : str
        Snapshot name, i.e. str() of the training Parameters, e.g. 'f_gender_e1-b08-l3m3-w5m4'.

    Returns
    -------
    Path
        Model file path within MODELPATH.
    """
    return SSDP301.with_stem(getSSDPName(snapshot))
