# utils/time_binning.py

import numpy as np
import pandas as pd

def generate_time_bins(start_ns, end_ns, bin_width_ns):
    """
    Generate an array of bin edges between start and end timestamps.
    """
    return np.arange(start_ns, end_ns + bin_width_ns, bin_width_ns)

def assign_bins(df, bin_edges):
    """
    Assign a time bin to each event based on its start timestamp.
    Adds a new column 'time_bin' to df.
    """
    df = df.copy()
    df['time_bin'] = pd.cut(df['start'], bins=bin_edges, labels=False, include_lowest=True)
    return df
