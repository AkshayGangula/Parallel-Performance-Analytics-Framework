# metrics/runtime_metrics.py

import pandas as pd

def compute_runtime_stats(df_runtime, rank, string_ids=None):
    """
    Compute CUDA Runtime API call statistics per time bin.

    Parameters:
        df_runtime (pd.DataFrame): Runtime activity data, must have 'start', 'end', 'time_bin'
        string_ids (pd.DataFrame, optional): For mapping nameId to API names

    Returns:
        pd.DataFrame: runtime API metrics per bin
    """
    if 'duration' not in df_runtime.columns:
        df_runtime['duration'] = df_runtime['end'] - df_runtime['start']

    if string_ids is not None and 'api_name' not in df_runtime.columns:
        id_to_name = dict(zip(string_ids['id'], string_ids['value']))
        df_runtime['api_name'] = df_runtime['nameId'].map(id_to_name)

    runtime_stats = (
        df_runtime
        .groupby('time_bin')
        .agg(
            runtime_avg_duration=('duration', 'mean'),
            runtime_call_count=('duration', 'count')
        )
        .reset_index()
    )
    runtime_stats['rank'] = rank
    return runtime_stats

def get_zoom_in_metrics(df_runtime, bin_list, id_to_name):
    zoomed = df_runtime[df_runtime['bin'].isin(bin_list)].copy()
    zoomed['duration'] = zoomed['end'] - zoomed['start']
    zoomed['api_name'] = zoomed['nameId'].map(id_to_name)
    # Ensure api_name is kept
    fields = ['start', 'end', 'duration', 'bin', 'api_name']
    for field in fields:
        if field not in zoomed.columns:
            zoomed[field] = 'Unknown'
    return zoomed[fields]
