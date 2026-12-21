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
from torchvision import io


class A:
    """
    A(ttributes) encoding of the P-DESTRE dataset.
    NOTE: This is just a subset of the original specification.
    See: http://p-destre.di.ubi.pt/download.html
    """
    def index(attr:str):
        return A.__dict__[attr]
    def names():
        return tuple(x for x in A.__dict__.keys() if not x.startswith('_'))[4:]
    def name(idx:int):
        return A.names()[idx]
    def count():
        return len(A.names())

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
    Labels with zero count have been removed (uncommented).
    NOTE: This is just a subset of the original specification.
    See: http://p-destre.di.ubi.pt/download.html
    """
    def sizes():
        return tuple(len(v) for k, v in L.__dict__.items() if not k.startswith('_') and isinstance(v, tuple))
    def labels(attr):
        if isinstance(attr, str): return L.__dict__[attr]
        elif isinstance(attr, int): return L.labels(A.name(attr))
    def size(attr):
        return len(L.labels(attr))

    gender=(
        'male',
        'female',
        'unknown',
    )
    age=(
        '0-11',
        '12-17',
        '18-24',
        '25-34',
        '35-44',
        '45-54',
        '55-64',
        #'>65',
        'unknown',
    )
    height=(
        'child',
        'short',
        'medium',
        'tall',
        #'unknown',
    )
    body=(
        'thin',
        'medium',
        'fat',
        #'unknown',
    )
    ethnicity=(
        'white',
        'black',
        'asian',
        'indian',
        #'unknown',
    )
    haircolor=(
        'black',
        'brown',
        'blond',
        #'red',
        'gray',
        'occluded',
        'unknown',
    )
    glasses=(
        'optical',
        'sun',
        'none',
        'unknown',
    )
    accessories=(
        'bag',
        'backpack',
        'trolley bag',
        #'umbrella',
        #'sport bag',
        'market bag',
        'nothing',
        'unknown',
    )
    action=(
        'walking',
        #'running',
        'standing',
        'sitting',
        #'cycling',
        #'exercising',
        #'petting',
        'telephoning',
        #'leaving bag',
        #'falling',
        #'fighting',
        #'dating',
        #'offending',
        #'trading',
    )


class M:
    Training=0
    Testing=1
    Complete=2


class HDF5Wrapper:
    """
    Picklable, lazily opened read-only HDF5 file.

    Since Python 3.14 the default multiprocessing start method on Linux is
    'forkserver', so datasets get pickled when DataLoader workers are started.
    h5py objects cannot be pickled, so only the file path is pickled and each
    process opens its own file handle on first access.
    Attribute and item access is forwarded to the underlying h5py.File.
    """

    def __init__(self, filepath):
        """
        Parameters
        ----------
        filepath : str or Path
            Path to the HDF5 file. It is not opened until first access.
        """
        self.filepath = filepath
        self._file = None

    @property
    def file(self):
        """
        Underlying file, opened read-only on first access.

        Returns
        -------
        h5py.File
            File handle owned by the current process.
        """
        if self._file is None:
            self._file = h5py.File(self.filepath, "r")
        return self._file

    def __getattr__(self, name):
        """
        Forward attribute access to the underlying h5py.File.
        """
        return getattr(self.file, name)

    def __getitem__(self, key):
        """
        Forward item access to the underlying h5py.File, e.g. h5db['videos'].
        """
        return self.file[key]

    def __getstate__(self):
        """
        Pickle the file path only, the file handle is not picklable.
        """
        return {'filepath': self.filepath}

    def __setstate__(self, state):
        """
        Restore from pickled state; the file is reopened lazily.
        """
        self.filepath = state['filepath']
        self._file = None


class PDESTREI(Dataset):
    """
    Interface for PDESTRE datasets.
    It is based on an hdf5 database and implements the main logic.
    The P-DESTRE dataset is the result of a joint effort from researchers at the University of Beira Interior (Portugal)
    and at the JSS Science and Technology University (India).

    The train/test split runs over whole videos: the videos are put in a random order (seed), the split is set to
    the video boundary nearest to the requested fraction of frames, so neighbouring frames and scenes never end up in
    both sets. The items are in video order, shuffling is up to the DataLoader.
    """

    def __init__(self, rootdir, data='videos/original', transform=None, mode=M.Complete, split=0.8, step=1, seed=0):
        """
        Parameters
        ----------
        rootdir : Path
            Root directory of the dataset (annotation.hdf5, videos, images).
        data : str, optional
            Subdirectory of the frames. The default is 'videos/original'.
        transform : callable, optional
            Transform of the (frame, boxes, classes) tuples. The default is None.
        mode : M, optional
            Training (first part of the videos), Testing (the rest) or Complete. The default is M.Complete.
        split : float, optional
            Fraction of the frames for training, moved to the nearest video boundary (the actual fraction is
            stored in self.split). The default is 0.8.
        step : int, optional
            Use every step-th frame of the selected videos, e.g. a smaller test set from all test videos.
            The default is 1.
        seed : int, optional
            Seed of the video order, i.e. of the split: the same seed gives the same split in every process.
            The default is 0.
        """
        self.rootdir = root = Path(rootdir)
        self.video = root/data
        self.annot = root/'annotation.hdf5'
        self.transform = transform
        self.h5db = h5db = HDF5Wrapper(self.annot)
        self.mode = mode
        self.split = split
        self.seed = seed

        self.tracks = tuple(h5db['videos'].keys())
        self.accframes = h5db['accframes'][:]

        # videos in random order, split at the video boundary nearest to the requested fraction of frames
        ends = self.accframes
        starts = np.concatenate([[0], ends[:-1]])
        order = np.random.default_rng(seed).permutation(len(ends))
        bounds = np.concatenate([[0], np.cumsum((ends - starts)[order])])
        k = int(np.abs(bounds - split*ends[-1]).argmin())
        match mode:
            case M.Training:
                videos, self.split = order[:k], bounds[k]/ends[-1]
            case M.Testing:
                videos, self.split = order[k:], bounds[k]/ends[-1]
            case _:
                videos, self.split = order, 1.0
        # global frame indices of the selected videos, in video order
        self.indices = np.concatenate([np.arange(starts[v], ends[v]) for v in videos])[::step]

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        f, b, l = self._fetchItem(self.indices[index])
        if self.transform: return self.transform((f, b, l))
        else: return f, b, l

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


# NOTE: currently not functional for known reasons: torchvision.io.VideoReader was removed (torchvision 0.29).
# Use PDESTREImg instead.
class PDESTREVid(PDESTREI):
    """
    PDESTRE dataset for videos.
    """

    def __init__(self, rootdir, size='768', mode=M.Complete, split=0.8, step=1, seed=0, transform=None):
        super().__init__(
            rootdir,
            data=f"videos/{size}",
            transform=transform,
            mode=mode,
            split=split,
            step=step,
            seed=seed,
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

    def __init__(self, rootdir, size='1920', mode=M.Complete, split=0.8, step=1, seed=0, transform=None):
        super().__init__(
            rootdir,
            data=f"images/{size}",
            transform=transform,
            mode=mode,
            split=split,
            step=step,
            seed=seed,
        )

    def _getFrame(self, ti, tn, fv):
        path = str(self.video/tn/f"{fv:04d}.jpg")
        return io.read_image(path)
