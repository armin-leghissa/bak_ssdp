"""
Created on Sun Apr  3 19:37:31 2022
@author: armin

Some less important expermiments on video streams.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

# NOTE: currently not functional for known reasons: torchvision.io.VideoReader was removed (torchvision 0.29).

import env
from util.visual import plotImage
from torchvision import io, set_video_backend


path = env.DATA_PDESTRE/'videos/23-10-2019-1-1.MP4'
use_gpu = False


# video for torchvision via ffmpeg is more efficient.
set_video_backend('video_reader')

# NOTE for some reason, metadata has a different structure on gpu and cpu!!!
if use_gpu:
    vreader = io.VideoReader(str(path),"video", device='cuda:0')
    meta = vreader.get_metadata()['video']
    dur, fps = meta.values()
else:
    vreader = io.VideoReader(str(path),"video", num_threads=8)
    meta = vreader.get_metadata()['video']
    (dur,), (fps,) = meta.values()

frames = round(dur*fps)

print(f"Loaded video '{path.name}':")
print(f"\tlength: {dur:.02f} s")
print(f"\tframes: {frames}")
print(f"\tfps   : {fps:.02f}")


def showFrameNr(findex):
    pts = findex/fps
    print(f"Showing frame #{findex}...")

    # NOTE for some reason, frame has a different structure on gpu and cpu!!!
    # NOTE even the fucking tensor is a different format!
    if use_gpu: frame = next(vreader.seek(pts))['data'].permute(2,0,1)
    else: frame = next(vreader.seek(pts))['data']

    print(frame.shape)
    plotImage(frame.cpu(), f"frame #{findex} at {pts:.02f}sec")


def showInteractive():
    """
    Interactively ask for frames to show.
    NOTE sometimes does not work on ipython!
    """
    print("Detector test. Exit by entering 'q'.")
    while True:
        line = input("frame >_ ")
        if line == "q":
            print("Bye.")
            break
        else:
            showFrameNr(int(line))


showFrameNr(0)
