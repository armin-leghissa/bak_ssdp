#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 28 13:41:42 2021

@author: armin
"""

from detectorsorig.base import ProxyDetector
from time import perf_counter_ns as time
from statistics import median, mean

from torch.backends import cudnn
from torch.cuda import synchronize


class PerfDetector(ProxyDetector):
    def __init__(self, detector, count=10):
        super().__init__(detector)
        # config backends for benchmarking accordingly
        cudnn.benchmark = detector.accelerated

        self.count = max(1,count)
        self.stats={'frames':0, 'prep':[], 'net':[], 'dec':[]}

    def cleanup(self, frames=0):
        self.stats['prep'].clear()
        self.stats['net'].clear()
        self.stats['dec'].clear()
        self.stats['frames'] = frames

    def process(self, uris, treshold=0.4):
        self.cleanup(len(uris))
        accelerated = self.detector.accelerated

        # perform a warmup execution to force lazy-initialisation:
        inputs, results = super().process(uris, treshold)

        # collect timings
        for i in range(self.count):
            if accelerated: synchronize()
            t0 = time()
            _, tensor = self.prepare(uris)
            if accelerated: synchronize()
            t1 = time()

            detections = self.classify(tensor)
            if accelerated: synchronize()
            t2 = time()

            self.decode(detections, treshold)
            if accelerated: synchronize()
            t3 = time()

            # calculate ms of steps
            p, n, c = (t1-t0)/1000000, (t2-t1)/1000000, (t3-t2)/1000000
            self.stats['prep'].append(p)
            self.stats['net'].append(n)
            self.stats['dec'].append(c)
            print(f"Perf run {i+1} of {self.count}: {round(p+n+c, 2)} ms.")

        return inputs, results


    def printstats(self, p=2):
        frames, prep, net, dec = self.stats.values()
        prepx = mean(prep)/frames
        prepy = median(prep)/frames
        netx = mean(net)/frames
        nety = median(net)/frames
        decx = mean(dec)/frames
        decy = median(dec)/frames
        totalx = prepx+netx+decx
        totaly = prepy+nety+decy
        output = \
f"""
Execution statistics: median/mean for {frames} images, {self.count} times.
---------------------------------------------------

total:         {round(totaly,p):>6} / {round(totalx,p):>6} ms.
---------------------------------------------------
prepare:
frametime    : {round(prepy,p):>6} / {round(prepx,p):>6} ms.
FPS          : {round(1000/prepy,p):>6} / {round(1000/prepx,p):>6}

network:
frametime    : {round(nety,p):>6} / {round(netx,p):>6} ms.
FPS          : {round(1000/nety,p):>6} / {round(1000/netx,p):>6}

decoding:
frametime    : {round(decy,p):>6} / {round(decx,p):>6} ms.
FPS          : {round(1000/decy,p):>6} / {round(1000/decx,p):>6}
---------------------------------------------------
"""
        print(output)
