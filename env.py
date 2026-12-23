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

# plot locations (versioned, in git-lfs), figures of the thesis are copied from there to arbeit/gfx manually
PLOT_BASE=Path(__file__).resolve().parent/"plots"
PLOT_TRAINING=PLOT_BASE/"training"
PLOT_METRIC=PLOT_BASE/"metric"
PLOT_STATISTIC=PLOT_BASE/"statistic"


def getModelPath(name:object) -> Path:
    """
    Path of a trained SSDP301 model, as written by SSDTrainer.save().

    Parameters
    ----------
    name : str or Parameters
        Model name, by default the training Parameters (their str(), e.g. 'f_gender_e1-b08-l3m3-w5m4').

    Returns
    -------
    Path
        MODELPATH/ssdp301_<name>.pt
    """
    return MODELPATH/f"{SSDP301.stem}_{name}{SSDP301.suffix}"

def getPlotPath(name:object, folder:Path=PLOT_TRAINING, suffix:str='.pdf') -> Path:
    """
    Path of a plot file.

    Parameters
    ----------
    name : str or Parameters
        Plot name, e.g. the training Parameters (their str()) or a metric name such as 'attribute_PR'.
    folder : Path, optional
        Plot location. The default is PLOT_TRAINING (training curves), e.g. PLOT_METRIC for metric plots,
        PLOT_STATISTIC for dataset statistics.
    suffix : str, optional
        File type. The default is '.pdf'.

    Returns
    -------
    Path
        <folder>/<name><suffix>, the folder is created if missing.
    """
    folder.mkdir(parents=True, exist_ok=True)
    return folder/f"{name}{suffix}"
