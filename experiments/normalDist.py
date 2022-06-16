"""
Created on Thu Jun 16 14:17:15 2022
@author: armin

Experimenting with normal distributed random numbers for random crop etc.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import torch as t
import matplotlib.pyplot as p

# image and crop width
wi, wc = 768, 300
wm = wi-wc # max width
wµ = wm/2 # mean
ws = 40 # sd

# values for x-axis
xs = t.arange(1,6)

# demonstrate the positioning of the crop window,
# normal-distributed around the mean=234, with sd=40
ys = t.normal(mean=wµ, std=t.ones(5)*ws).clamp(0, wm)

# plot the 5 generated samples, mean-line and max-line
p.bar(xs, ys, zorder=3)
p.hlines((wµ, wm), 0.5, 5.5, color=('orange','red'), zorder=4)
p.grid()
p.show()
