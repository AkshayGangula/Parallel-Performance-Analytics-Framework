# utils/time_binning.py

import numpy as np
import pandas as pd

def generate_time_bins(start_ns, end_ns, bin_width_ns):
    """
    Generate an array of bin edges between start and end timestamps.
    """
    return np.arange(start_ns, end_ns + bin_width_ns, bin_width_ns)

def assign_bins(df, bin_edges, timestamp_col='start'):
    """
    Assign a time bin index to each event based on its timestamp.
    Adds a new column 'bin' to df.
    
    Parameters:
        df: pandas DataFrame with a timestamp column (default 'start')
        bin_edges: array of bin edges (in ns)
        timestamp_col: which column to use for binning (default: 'start')
    """
    assert timestamp_col in df.columns, f"Missing timestamp column '{timestamp_col}' in DataFrame"
    df = df.copy()
    df['bin'] = pd.cut(df[timestamp_col], bins=bin_edges, labels=False, include_lowest=True)
    return df

