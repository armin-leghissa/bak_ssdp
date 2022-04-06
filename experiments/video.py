#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Some less important expermiments on video streams.

Created on Sun Apr  3 19:37:31 2022

@author: armin
"""


import env
#from experiments.utils import imgprint

from torchvision import io, set_video_backend


path = env.DLPATH/"video.mp4"

# video for torchvision via ffmpeg seems currently broken.
set_video_backend('video_reader')
frames = io.read_video(path)
