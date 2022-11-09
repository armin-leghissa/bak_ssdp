"""
Created on Sat Nov  6 18:05:28 2021
@author: armin

Tests on gpu and cpu.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

from time import perf_counter_ns as time
import torch


def op(tensors, repeat=10):
    te1, te2 = tensors
    t0=time()
    for i in range(repeat): te1*te2
    t1=time()
    return round(((t1-t0)/repeat)/1000)


# some tensrors for testing
def tc(big=True, gpu=True):
    s=10000 if big else 100
    d = torch.device('cuda') if gpu else torch.device('cpu')
    t1 = torch.rand(s,s, dtype=torch.float32, device=d)
    t2 = torch.rand(s,s, dtype=torch.float32, device=d)
    return (t1, t2)


print(f"Big GPU tensors: {op(tc())} ms.")
print(f"Big CPU tensors: {op(tc(gpu=False))} ms.")

print(f"Small GPU tensors: {op(tc(big=False))} ms.")
print(f"Small CPU tensors: {op(tc(False, False))} ms.")
