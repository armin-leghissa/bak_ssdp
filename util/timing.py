"""
This module contains utility functions and classes related to timing tasks.
"""

from datetime import datetime
from time import perf_counter_ns as time
from torch.cuda import synchronize


class TimerI:
    """
    Interface for timers, performs the basic logic.
    """
    def __init__(self, reset=True):
        self.reset = reset
        self.start = self._now()

    def __str__(self):
        return str(self.get())

    def __repr__(self):
        return str(self)

    def _now(self):
        pass

    def begin(self):
        self.start = self._now()

    def get(self):
        """
        Returns the duration since creation or last get() call.
        """
        stop = self._now()
        dur = stop - self.start
        if self.reset: self.start = stop
        return dur


class Timer(TimerI):
    """
    Simple counter which measures the elapsed time between two time points.
    The start point is defined by creation or by the now() call.
    Calling get() or converstion to str provides the elapsed time.
    It can be used for simple benchmarking tasks.
    """
    def __init__(self, millis=False, reset=True):
        """
        Create new time counter for counting durations.

        Parameters
        ----------
        reset : bool, optional
            Whether counter shall resets with every get() or __str__() call. The default is True.
        millis : bool, optional
            Whether utilize milliseconds. The default is False.
        """
        super().__init__(reset)
        self.millis = millis

    def __str__(self):
        """
        Get string representation [HH:]MM:SS[.mmm] of currently elapsed time.
        Hours (HH) are automatically omitted if zero, milliseconds (mmm) are omitted according milis parameter of constructor.
        When reset parameter of constructor is True, this call also resets the counter.
        """
        dur = self.get()

        if self.millis:
            h, rem = divmod(dur.seconds, 3600)
            m, s = divmod(rem, 60)
            ms = round(dur.microseconds/1000)
            if h > 0: return f"{h:02d}:{m:02d}:{s:02d}.{ms:03d}"
            else: return f"{m:02d}:{s:02d}.{ms:03d}"
        else:
            h, rem = divmod(round(dur.total_seconds()), 3600)
            m, s = divmod(rem, 60)
            if h > 0: return f"{h:02d}:{m:02d}:{s:02d}"
            else: return f"{m:02d}:{s:02d}"

    def _now(self):
        return datetime.now()


class Precision:
    ns=(1e0, 'ns')  # nano seconds
    us=(1e3, 'µs')  # micro seconds
    ms=(1e6, 'ms')  # milli seconds
    s =(1e9,  's')  # seconds


class PTimer(TimerI):
    """
    Precision timer of variable precision, nanosecs till secs.
    It is also suited for timing cuda tasks and synchronizes appropriately.
    """
    def __init__(self, precision=Precision.ms, gpu=True, reset=True):
        super().__init__(reset)
        self.precision = precision
        self.gpu = gpu

    def __str__(self):
        dur = self.get()
        return f"{dur:.3f} {self.precision[1]}"

    def _now(self):
        synchronize()
        return time()

    def get(self):
        if self.gpu: synchronize()
        return super().get()/self.precision[0]
