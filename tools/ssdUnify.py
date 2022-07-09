"""
Created on Sat Jul  9 16:35:38 2022
@author: armin

This tool simply loads the original ssd300 model file, unifies the labels structure and finally saves it.
The new model is an original ssd300 model, but specialized for inference only.
The reason for this is a simpler, unified comparison of other, aligned/trained models.

Keys of original model: ['epoch', 'iteration', 'optimizer', 'scheduler', 'label_map', 'model']
Keys of the new model : ['model', 'labels']
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env
import torch


# load original model as ssd300 (labels and parameters for now)
model300 = torch.load(env.SSD300_ORIGINAL)
model = model300['model']

# save unified model (convert labels format for the sake of unified usage)
labels = model300['label_map']
labels = tuple(labels.values()) # also contains background label

# new dictionary wit currently only labels and parameters
model300n = {
    'model' : model,
    'labels' : labels
}

torch.save(model300n, env.SSD300)
