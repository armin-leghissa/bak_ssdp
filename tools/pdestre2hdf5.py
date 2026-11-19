"""
Created on Thu May 12 19:51:59 2022
@author: armin

Script which converts a subset of the P-DESTRE dataset from csv to hdf5 for faster access.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env

import csv
import h5py
import ffmpeg
import numpy as np

from itertools import accumulate
from sortedcontainers import SortedSet, SortedDict

annotations = env.DATA_PDESTRE/'annotation'
videos      = env.DATA_PDESTRE/'videos/original'
hdf5        = env.DATA_PDESTRE/'annotation.hdf5'


class A:
    """
    A(ttributes) encoding of the P-DESTRE dataset, as in data.pdestre.A.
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
    L(abels) of the corresponding attributes of the P-DESTRE dataset, complete.
    In contrast to data.pdestre.L, this contains all labels of the original csv annotations,
    in their original order, including the labels with zero count.
    The conversion needs the complete label sets to find and remove the labels with zero count,
    which results in the reduced labels of data.pdestre.L.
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
        '>65',
        'unknown',
    )
    height=(
        'child',
        'short',
        'medium',
        'tall',
        'unknown',
    )
    body=(
        'thin',
        'medium',
        'fat',
        'unknown',
    )
    ethnicity=(
        'white',
        'black',
        'asian',
        'indian',
        'unknown',
    )
    haircolor=(
        'black',
        'brown',
        'blond',
        'red',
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
        'umbrella',
        'sport bag',
        'market bag',
        'nothing',
        'unknown',
    )
    action=(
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
        'trading',
    )


csizes = np.array(L.sizes(), dtype=np.uint8)


class F:
    """
    F(ields) encoding of the P-DESTRE dataset.
    The numbers encode the data field indices in the original csv file.
    NOTE: This is just a subset of the original specification.
    See: http://p-destre.di.ubi.pt/download.html
    """
    # NOTE: dunder entries are skipped, since Python 3.13 a class has e.g. __firstlineno__ (int).
    def attributes():
        return tuple(v for k, v in F.__dict__.items() if not k.startswith('_') and isinstance(v, int))[5:]
    def coords():
        return tuple(v for k, v in F.__dict__.items() if not k.startswith('_') and isinstance(v, int))[1:5]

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


def parseTracks():
    """
    Parse annotations directory for all annotation files.
    """
    h5db = h5py.File(hdf5, "w")
    videos = h5db.create_group('videos', track_order=True)
    accframes = []
    detections = []

    for trackfile in SortedSet((f for f in annotations.iterdir())):
        with trackfile.open(mode='r') as file:
            data = csv.reader(file)
            tname = trackfile.stem

            # create group for each track
            track = videos.create_group(tname)
            nframes, size, classes = parseTrack(track, data, tname)
            detections.append(classes)
            print(f"Parsed {tname}, size={size}.")

            if accframes: accframes.append(accframes[-1]+nframes)
            else: accframes.append(nframes)

    h5db.create_dataset("accframes", dtype=np.uint32, data=accframes, compression="gzip", compression_opts=9)
    h5db.close()
    return np.concatenate(detections)

def parseTrack(track, data, tname):
    """
    Parse content of one track or annotation file, respectively.
    """
    frames = SortedDict()
    bboxes  = []
    classes = []

    # grab corresponding video meta data
    meta = ffmpeg.probe((videos/tname).with_suffix('.MP4'), select_streams="v")['streams'][0]
    size = np.array([meta['width'], meta['height']], dtype=np.float32)
    vframes = int(meta['nb_frames'])
    duration = float(meta['duration'])
    a, b = meta['r_frame_rate'].split('/')
    fps = float(a)/float(b)
    del meta, a, b

    # each row is a frame annotation
    for row in data:
        frame = int(row[F.frame])-1 # one-based

        # discard invalid frame indices
        if frame >= vframes:
            print(f"WARNING! Track '{tname}': indices exceed vframes={vframes}")
            break

        # attribute classes
        cvector = np.fromiter((int(row[a]) for a in F.attributes()), dtype=np.uint8)
        bvector = np.fromiter((float(row[c]) for c in F.coords()), dtype=np.float32)
        # ltwh -> ltrb = p1p2 format, needed by SSD
        bvector[2:]+=bvector[:2]
        # make relative box coords, so we can utilize different video sizes
        bvector[:2]/=size
        bvector[2:]/=size
        frames.setdefault(frame, 0)
        frames[frame]+=1
        bboxes.append(bvector)
        classes.append(cvector)

    nframes = len(frames)
    accframes = list(zip(frames.keys(), accumulate(frames.values())))

    # write meta info to attributes
    track.attrs.create('nframes', nframes, dtype=np.uint16)
    track.attrs.create('vframes', vframes, dtype=np.uint16)
    track.attrs.create('size', size)
    track.attrs.create('duration', duration, dtype=np.float32)
    track.attrs.create('fps', fps, dtype=np.float32)
    # write collected data to track group
    track.create_dataset('boxes', dtype=np.float32, data=bboxes, compression="gzip", compression_opts=9)
    track.create_dataset('classes', dtype=np.uint8, data=classes, compression="gzip", compression_opts=9)
    track.create_dataset('frames', dtype=np.uint32, data=accframes, compression="gzip", compression_opts=9)
    return nframes, tuple(size.astype(np.uint32)), np.stack(classes)

def getZeroIndices(allclasses):
    zis0, zis1 = [], []
    for a in range(A.count()):
        size = L.sizes()[a]
        labels = allclasses[:,a]
        counts = np.count_nonzero(np.arange(size)==labels[:,None], axis=0)
        zi = np.where(counts==0)[0].astype(np.uint8)
        # original and corrected indices for iterative application
        zis0.append(zi)
        zis1.append(zi-np.arange(len(zi), dtype=np.uint8))
    return zis0, zis1

def removeZeroCountLabels(zis):
    h5db = h5py.File(hdf5, "r+")
    videos = h5db['videos'].values()

    for v in videos:
        classes = v['classes'][...]
        for a in range(A.count()):
            # update pdestre metadata here.
            c = classes[:,a]
            for z in zis[a]: c -= (c > z)
        # no label shall have index 0 (for background only)
        classes += 1
        v['classes'][...] = classes
    h5db.close()

def main():
    #h5py.get_config().track_order = True
    allclasses = parseTracks()
    ziorig, zicorrected = getZeroIndices(allclasses)
    for zi in ziorig: print(zi)
    removeZeroCountLabels(zicorrected)

if __name__=="__main__":
    main()
