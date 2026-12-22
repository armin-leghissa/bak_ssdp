"""
Created on Fri Jun 10 17:52:46 2022
@author: armin

Statistics for the P-DESTRE dataset. The charts are saved to env.PLOT_STATISTIC.
This file is part of the project SSD300P, based on NVIDIA's SSD300v1.1
"""

import env
import h5py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from data.pdestre import L, A
from util.timing import Timer


dset = None
rel  = True
duration = Timer()

annot = env.DATA_PDESTRE/'annotation.hdf5'
h5db = h5py.File(annot, "r")
attributes = None
data=None

def getSeries(attrib, sort=True, normalize=True):
    series=data.groupby(attrib).size()
    # sanitize series, not all classes might be utilized
    #series=series.reindex(index=range(len(L.labels(attrib))), fill_value=0)
    series=series.reindex(index=range(1, len(L.labels(attrib))+1), fill_value=0)
    series = series.set_axis(L.labels(attrib))
    if sort: series.sort_values(inplace=True)
    series.name = f"Attribute '{attrib}'"
    if normalize: series/=data.shape[0]/100
    return series

def savePlot(name):
    """Save the current figure as env.PLOT_STATISTIC/<name>.pdf."""
    plt.savefig(env.getPlotPath(name, env.PLOT_STATISTIC), bbox_inches='tight', pad_inches=0.0)

def mkPct(labels):
    n = 0
    def mpct(pct):
        nonlocal n
        label = labels[n]
        n+=1
        return f"{label}\n{pct:1.1f}%"
    return mpct

def pieCharts():
    for attrib in A.names():
        series = getSeries(attrib)
        print()
        print(series)
        series.plot.pie(
            autopct='%1.1f%%',
            #autopct=mkPct(series.index),
            #labels=None,
            startangle=67.5,
            wedgeprops={'linewidth': 1.0, 'edgecolor': 'white'},
            figsize=(6,6))
        plt.tight_layout(pad=0)
        savePlot(f"{attrib}_pie")
        plt.show()

def printWeights(name, weights):
    print(f"weights {name}:")
    print(weights.to_numpy())
    print()

def barCharts():
    for attrib in A.names():
        series = getSeries(attrib, normalize=False)
        seriesp = series/data.shape[0]
        seriesn = seriesp*100
        print()
        print(series)
        print()
        printWeights("invP", 1.0-seriesp)
        # printWeights("ins", 1/series)
        # printWeights("isns", 1/np.sqrt(series))
        # printWeights("xn", series.sum()/series)
        printWeights("xNn", series.sum()/(series.size*series))
        _, ax = plt.subplots()
        seriesn.plot(kind='bar', rot=-30, zorder=3, ax=ax)
        ax.set_title(f"Attribute '{attrib}'")
        ax.set_ylabel("Frequency [%]")
        # add abs values to bars
        for rect, val in zip(ax.patches, series):
            h = rect.get_height()
            w = rect.get_width()
            x = rect.get_x()
            ax.text(x+w/2, h, val, ha='center', va='bottom')
        ax.grid()
        savePlot(attrib)
        plt.show()

def description():
    with pd.option_context(
            'display.max_rows', None,
            'display.max_columns', None,
            'display.precision', 3,
            'display.width', 1000,
            'display.float_format', '{:,.2f}'.format):
        stats = data.describe()
        print(stats)
        return stats


def main():
    np.set_printoptions(precision=4, linewidth=120)
    global attributes
    global data
    duration.begin()
    # load data from hdf5 as on big tensor of all attributes per person
    videos = h5db['videos']
    for vn in videos:
        classes = videos[vn]['classes'][:]
        if attributes is None: attributes = classes
        else: attributes = np.concatenate((attributes, classes), axis=0)
    print(f"Extracting data took {duration}.")
    data=pd.DataFrame(attributes, columns=A.names())
    print(f"Creating dataframe took {duration}.")
    barCharts()

if __name__=="__main__":
    main()
