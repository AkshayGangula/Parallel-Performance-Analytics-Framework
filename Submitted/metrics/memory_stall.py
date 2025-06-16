# ==========================================
# File: metrics/memory_stall.py
# ==========================================

import pandas as pd
from utils.time_binning import assign_bins

def compute_memory_stall(trace_data, bin_edges, rank, zoom_bins):
    """
    Compute memory stall durations where kernel starts after memcpy ends
    on the same stream and device, per bin.

    Returns:
        DataFrame with ['bin', 'rank', 'stall_mean', 'stall_std']
    """
    memcpy_df = trace_data['CUPTI_ACTIVITY_KIND_MEMCPY']
    kernel_df = trace_data['CUPTI_ACTIVITY_KIND_KERNEL']

    # Assign bins to both tables
    memcpy_df = assign_bins(memcpy_df, bin_edges)
    kernel_df = assign_bins(kernel_df, bin_edges)

    if zoom_bins is None:
        zoom_bins = sorted(memcpy_df['bin'].dropna().unique())

    result_rows = []

    for b in zoom_bins:
        memcpy_bin = memcpy_df[memcpy_df['bin'] == b]
        kernel_bin = kernel_df[kernel_df['bin'] == b]

        common_streams = set(memcpy_bin['streamId']).intersection(kernel_bin['streamId'])
        if not common_streams:
            continue

        memcpy_bin = memcpy_bin[memcpy_bin['streamId'].isin(common_streams)]
        kernel_bin = kernel_bin[kernel_bin['streamId'].isin(common_streams)]

        merged = pd.merge(memcpy_bin, kernel_bin, on='streamId', suffixes=('_memcpy', '_kernel'))
        merged = merged[merged['end_memcpy'] <= merged['start_kernel']]
        merged['stall_duration'] = merged['start_kernel'] - merged['end_memcpy']
        merged['bin'] = b

        if not merged.empty:
            row = {
                'bin': b,
                'rank': rank,
                'stall_mean': merged['stall_duration'].mean(),
                'stall_std': merged['stall_duration'].std()
            }
            result_rows.append(row)

    if result_rows:
        result_df = pd.DataFrame(result_rows)
    else:
        result_df = pd.DataFrame(columns=['bin', 'rank', 'stall_mean', 'stall_std'])

    return result_df


def get_zoom_in_metrics(memcpy_df, kernel_df, bin_edges, bin_list):
    """
    Extracts stall event records for selected bins.
    Returns merged stall events with start, end, stall_duration, bin, deviceId.
    """
    memcpy_df = assign_bins(memcpy_df, bin_edges)
    kernel_df = assign_bins(kernel_df, bin_edges)

    memcpy_zoom = memcpy_df[memcpy_df['bin'].isin(bin_list)]
    kernel_zoom = kernel_df[kernel_df['bin'].isin(bin_list)]

    common_streams = set(memcpy_zoom['streamId']).intersection(kernel_zoom['streamId'])
    memcpy_zoom = memcpy_zoom[memcpy_zoom['streamId'].isin(common_streams)]
    kernel_zoom = kernel_zoom[kernel_zoom['streamId'].isin(common_streams)]

    merged = pd.merge(memcpy_zoom, kernel_zoom, on='streamId', suffixes=('_memcpy', '_kernel'))
    merged = merged[merged['end_memcpy'] <= merged['start_kernel']]
    merged['stall_duration'] = merged['start_kernel'] - merged['end_memcpy']
    merged['bin'] = merged['bin_memcpy']
    merged['start'] = merged['start_kernel']
    merged['end'] = merged['end_kernel']
    merged['deviceId'] = merged['deviceId_memcpy']

    fields = ['start', 'end', 'stall_duration', 'bin', 'deviceId']
    return merged[fields]

