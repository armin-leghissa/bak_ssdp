"""
Created on Sun May  8 15:47:42 2022
@author: armin

P-Destre dataset utilities and classes.
The P-DESTRE dataset is the result of a joint effort from researchers at the University of Beira Interior (Portugal)
and at the JSS Science and Technology University (India).
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""


import csv
import h5py

from pathlib import Path
from bisect import bisect_right as bright
from sortedcontainers import SortedDict, SortedList

from torch import load, save, tensor, from_numpy, cat, jit, float32, uint8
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
        return L.__dict__[attr]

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


class PDESTREI(Dataset):
    """
    Interface for PDESTRE datasets.
    """

    def __init__(self, rootdir, transform, data='videos', annot='annotation'):
        self.rootdir = root = Path(rootdir)
        self.video = root/data
        self.annot = root/annot
        self.transform = (jit.script(transform) if transform else None)
        self.readers = dict()
        self.tracks = None

    def __getitem__(self, index):
        f, b, c = self._fetchitem(index)
        if self.transform: return self.transform((f, b, c))
        else: return f, b, c

    def _getVReader(self, ti):
        reader = self.readers.get(ti, None)
        if not reader:
            path = (self.video/self.tracks[ti]).with_suffix('.MP4')
            # NOTE GPU video reader is currently broken!
            reader = io.VideoReader(str(path),"video", num_threads=8, device='cpu')
            self.readers[ti] = reader

        meta = reader.get_metadata()['video']
        (dur,), (fps,) = meta.values()
        return reader, dur, fps

    def _getVFrame(self, fv, ti):
        vreader, dur, fps = self._getVReader(ti)
        # timestamp of the frame before the desired one is needed!
        pts = (fv-1)/fps
        return next(vreader.seek(pts))['data']

    def _fetchitem(self, index):
        """
        Fetches the dataset item which consists of image and optionally bboxes and classes.
        Virtual method to implement in subclass is utilized by __getitem__().
        """
        pass

    def nTracks(self):
        return len(self.tracks)


class PDESTRE(PDESTREI):
    """
    The P-DESTRE data sets are fully annotated at the frame level,
    by providing one text file for each video file (with the same name plus the ".txt" extension).
    """

    def __init__(self, rootdir, transform=None):
        super().__init__(rootdir, transform)
        self.model= self.annot.with_suffix('.pkl')
        self.tracks=SortedList((f.name for f in self.annot.iterdir()))
        self.frames = SortedDict()
        self._deserialize_data()
        self._serialize_data()

    def _deserialize_data(self):
        if self.model.exists():
            self.frames = load(self.model)
        else:
            for ti, tn in enumerate(self.tracks):
                self._load_track(ti, tn)

    def _serialize_data(self):
        if not self.model.exists():
            save(self.frames, self.model)

    def _load_track(self, ti, tn):
        with (self.annot/tn).open(mode='r') as file:
            data = csv.reader(file)
            for row in data:
                objects = self.frames.setdefault((ti, int(row[F.frame])), [])
                # ltwh format
                bvalues = tuple(float(row[c]) for c in F.coords())
                cvalues = tuple(int(row[a]) for a in F.attributes())
                bbox = tensor(bvalues, dtype=float32)
                clsf = tensor(cvalues, dtype=uint8)
                # ltrb = p1p2 format
                bbox[2:]+=bbox[:2]

                if not objects:
                    objects+=[bbox.unsqueeze(0), clsf.unsqueeze(0)]
                else:
                    bb, cc = objects
                    objects[0] = cat((bb, bbox.unsqueeze(0)))
                    objects[1] = cat((cc, clsf.unsqueeze(0)))

    def __len__(self):
        return len(self.frames)

    def _fetchitem(self, index):
        (ti, fi), (b, c) = self.frames.items()[index]
        f = self._getVFrame(fi, ti)
        return f, b, c


class P5DESTRE(PDESTREI):
    """
    The P-DESTRE data sets are fully annotated at the frame level.
    This is the version for the HDF5 annotation format.
    """

    def __init__(self, rootdir, testing=False, training=False, split=0.3, transform=None):
        super().__init__(rootdir, transform, data='videos768', annot='annotation.hdf5')
        self.h5db = h5db = h5py.File(self.annot, "r")
        self.testing=testing
        self.training=training

        # calculate split and data subset:
        tracks = tuple(h5db['videos'].keys())
        accframes = h5db['accframes'] #np.array(h5db['accframes'])
        split = round(len(accframes)*split)
        if testing:
            self.accframes = accframes[:split]
            self.tracks = tracks[:split]
        elif training:
            self.accframes = accframes[split:]-accframes[split-1]
            self.tracks = tracks[split:]
        else:
            self.accframes = accframes
            self.tracks = tracks

    def __len__(self):
        return self.accframes[-1]

    def _fetchitem(self, index):
        ti = bright(self.accframes, index)
        tn = self.tracks[ti]
        acc = self.accframes[max(ti-1, 0)]
        fi = (index if (index < acc) else (index - acc))
        vdata = self.h5db['videos'][tn]
        fv, end = vdata['frames'][fi]
        start = (0 if (fi < 1) else vdata['frames'][fi-1][1])
        classes = vdata['classes'][start:end]
        boxes   = vdata['boxes'][start:end]
        frame = self._getVFrame(fv, ti)
        return frame, from_numpy(boxes), from_numpy(classes)
