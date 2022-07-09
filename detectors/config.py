"""
Created on Wed May 25 23:06:42 2022
@author: armin
SSD network configurations.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


# original SSD300v1.1 (trained with coco) configuration set, unchanged.
SSD300_Coco = {
    'fig_size' : 300,
    'feat_size' : [38, 19, 10, 5, 3, 1],
    'steps' : [8, 16, 32, 64, 100, 300],
    # use the scales here: https://github.com/amdegroot/ssd.pytorch/blob/master/data/config.py
    'scales' : [21, 45, 99, 153, 207, 261, 315],
    'aspect_ratios' : [[2], [2, 3], [2, 3], [2, 3], [2], [2]],
}

# SSDP301 configuration, specialized for the PDESTRE dataset.
SSD300_PDESTRE = {
    'fig_size' : 300,
    'feat_size' : [38, 19, 10, 5, 3, 1],
    'steps' : [8, 16, 32, 64, 100, 300],
    # use the scales here: https://github.com/amdegroot/ssd.pytorch/blob/master/data/config.py
    'scales' : [21, 45, 99, 153, 207, 261, 315],
    'aspect_ratios' : [[2], [2, 3], [2, 3], [2, 3], [2], [2]],
}
