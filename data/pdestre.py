"""
Created on Sun May  8 15:47:42 2022
@author: armin

P-Destre dataset utilities and classes.
The P-DESTRE dataset is the result of a joint effort from researchers at the University of Beira Interior (Portugal)
and at the JSS Science and Technology University (India).
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import h5py
import numpy as np

from pathlib import Path
from bisect import bisect_right as bright

import torch as t
from torch.utils.data import Dataset
from torchvision import io, set_video_backend


# we want to utilize ffmpeg backend.
set_video_backend('video_reader')


class F:
    """
    F(ields) encoding of the P-DESTRE dataset.
    The numbers encode the data field indices in the original csv file.
    NOTE: This is just a subset of the original specification.
    See: http://p-destre.di.ubi.pt/download.html
    """
    def attributes():
        return tuple(x for x in F.__dict__.values() if isinstance(x, int))[5:]
    def coords():
        return tuple(x for x in F.__dict__.values() if isinstance(x, int))[1:5]

    frame=0
    x, y, w, h = 2, 3, 4, 5
    gender=10
    age=11
    height=12
    body=13
    ethnicity=14
    haircolor=15
    glasses=19
    accessories=24
    action=25

class A:
    """
    A(ttributes) encoding of the P-DESTRE dataset.
    NOTE: This is just a subset of the original specification.
    See: http://p-destre.di.ubi.pt/download.html
    """
    def index(attr:str):
        return A.__dict__[attr]

    gender=0
    age=1
    height=2
    body=3
    ethnicity=4
    haircolor=5
    glasses=6
    accessories=7
    action=8

class L:
    """
    L(abels) of the corresponding attributes of the P-DESTRE dataset.
    NOTE: This is just a subset of the original specification.
    See: http://p-destre.di.ubi.pt/download.html
    """
    def attributes():
        return tuple(x for x in L.__dict__.keys() if not x.startswith('_'))[3:]
    def sizes():
        return tuple(len(x) for x in L.__dict__.values() if isinstance(x, tuple))
    def labels(attr):
        if isinstance(attr, str): return L.__dict__[attr]
        elif isinstance(attr, int): return L.labels(L.attributes()[attr])

    gender=(
        'unknown',
        'male',
        'female',
    )
    age=(
        'unknown',
        '0-11',
        '12-17',
        '18-24',
        '25-34',
        '35-44',
        '45-54',
        '55-64',
        '>65',
    )
    height=(
        'unknown',
        'child',
        'short',
        'medium',
        'tall',
    )
    body=(
        'unknown',
        'thin',
        'medium',
        'fat',
    )
    ethnicity=(
        'unknown',
        'white',
        'black',
        'asian',
        'indian',
    )
    haircolor=(
        'unknown',
        'black',
        'brown',
        'blond',
        'red',
        'gray',
        'occluded',
    )
    glasses=(
        'unknown',
        'optical',
        'sun',
        'none',
    )
    accessories=(
        'unknown',
        'bag',
        'backpack',
        'trolley bag',
        'umbrella',
        'sport bag',
        'market bag',
        'nothing',
    )
    action=(
        'trading',
        'walking',
        'running',
        'standing',
        'sitting',
        'cycling',
        'exercising',
        'petting',
        'telephoning',
        'leaving bag',
        'falling',
        'fighting',
        'dating',
        'offending',
    )


class M:
    Training=0,
    Testing=1,
    Complete=2


class PDESTREI(Dataset):
    """
    Interface for PDESTRE datasets.
    It is based on an hdf5 database and implements the main logic.
    The P-DESTRE dataset is the result of a joint effort from researchers at the University of Beira Interior (Portugal)
    and at the JSS Science and Technology University (India).
    """

    PERMUTATION = None


    def __init__(self, rootdir, data='videos/original', transform=None, mode=M.Complete, split=0.8):
        self.rootdir = root = Path(rootdir)
        self.video = root/data
        self.annot = root/'annotation.hdf5'
        self.transform = (t.jit.script(transform) if transform else None)
        self.h5db = h5db = h5py.File(self.annot, "r")
        self.mode = mode
        self.split = split

        self.tracks = tuple(h5db['videos'].keys())
        self.accframes = h5db['accframes']
        l = self.accframes[-1]

        # global permutation shared by train and test set
        if PDESTREI.PERMUTATION is None:
            PDESTREI.PERMUTATION = np.random.permutation(l)

        # calculate split and data subset:
        if mode == M.Training:
            split = round(l*split)
            self.permutation = PDESTREI.PERMUTATION[:split]
        elif mode == M.Testing:
            split = round(l*split)
            self.permutation = PDESTREI.PERMUTATION[split:]
        else:
            self.permutation = PDESTREI.PERMUTATION
            self.split = 1.0

    def __len__(self):
        return len(self.permutation)

    def __getitem__(self, index):
        f, b, c = self._fetchItem(self.permutation[index])
        if self.transform: return self.transform((f, b, c))
        else: return f, b, c

    def _fetchItem(self, index):
        ti, tn, fi = self._frameInfo(index)
        vdata = self.h5db['videos'][tn]
        fv, end = vdata['frames'][fi]
        start = (0 if (fi < 1) else vdata['frames'][fi-1][1])
        classes = vdata['classes'][start:end]
        boxes   = vdata['boxes'][start:end]
        frame = self._getFrame(ti, tn, fv)
        return frame, t.from_numpy(boxes), t.from_numpy(classes)

    def _frameInfo(self, index):
        """
        Calculate track index, track name and frame index for given global index.
        """
        ti = bright(self.accframes, index)
        tn = self.tracks[ti]
        acc = self.accframes[max(ti-1, 0)]
        fi = (index if (index < acc) else (index - acc))
        return ti, tn, fi

    def _getFrame(self, ti, tn, fv):
        """
        Load frame by track index / track name and frame value.
        This method has to be implemented by subclasses.
        """
        pass


class PDESTREVid(PDESTREI):
    """
    PDESTRE dataset for videos.
    """

    def __init__(self, rootdir, size='768', mode=M.Complete, split=0.8, transform=None):
        super().__init__(
            rootdir,
            data=f"videos/{size}",
            transform=transform,
            mode=mode,
            split=split
        )
        self.readers = dict()

    def _getVReader(self, ti, tn):
        reader = self.readers.get(ti, None)
        if not reader:
            path = (self.video/tn).with_suffix('.MP4')
            # NOTE GPU video reader is currently broken!
            reader = io.VideoReader(str(path),"video", num_threads=8, device='cpu')
            self.readers[ti] = reader

        meta = reader.get_metadata()['video']
        (dur,), (fps,) = meta.values()
        return reader, dur, fps

    def _getFrame(self, ti, tn, fv):
        vreader, dur, fps = self._getVReader(ti, tn)
        # calculate timestamp for frame
        pts = fv/fps
        return next(vreader.seek(pts))['data']


class PDESTREImg(PDESTREI):
    """
    PDESTRE dataset for images.
    """

    def __init__(self, rootdir, size='1280', mode=M.Complete, split=0.8, transform=None):
        super().__init__(
            rootdir,
            data=f"images/{size}",
            transform=transform,
            mode=mode,
            split=split
        )

    def _getFrame(self, ti, tn, fv):
        path = str(self.video/tn/f"{fv:04d}.jpg")
        return io.read_image(path)
