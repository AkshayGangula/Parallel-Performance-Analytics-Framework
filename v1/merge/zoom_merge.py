# ==========================================
# File: merge/zoom_merge.py
# -- CORRECTED to fix KeyError --
# ==========================================

import os
import pandas as pd
import time
import psutil
import sqlite3

from config import CSV_OUTPUT_DIR
from metrics.memory_stall import compute_memory_stall
from metrics.memory_metrics import compute_memcpy_stats, get_zoom_in_metrics as get_memcpy_zoom_in_metrics
from metrics.kernel_metrics import compute_kernel_stats, get_zoom_in_metrics as get_kernel_zoom_in_metrics
from metrics.sync_metrics import compute_sync_stats, get_zoom_in_metrics as get_sync_zoom_in_metrics
from metrics.runtime_metrics import compute_runtime_stats, get_zoom_in_metrics as get_runtime_zoom_in_metrics
from utils.loader import load_single_table_for_bin
from utils.time_binning import assign_bins

def zoom_in_analysis(db_paths, top_bins, bin_edges):
    """
    Compute zoom-level metrics and extract zoomed event data for selected top bins.
    Saves both per-bin summary metrics and per-event records for insight and plotting.
    Logs memory usage and processing time.
    """
    zoom_memcpy_stats = []
    zoom_stall_stats = []
    zoom_kernel_stats = []
    zoom_sync_stats = []
    zoom_runtime_stats = []

    zoom_memcpy_events = []
    zoom_kernel_events = []
    zoom_sync_events = []
    zoom_runtime_events = []

    os.makedirs("results/logs", exist_ok=True)
    log_path = os.path.join("results/logs", "zoom_in_analysis_log.txt")
    log_lines = []

    t0 = time.time()
    process = psutil.Process()

    for rank, db_path in enumerate(db_paths):
        print(f"[Zoom] Rank {rank}: Processing {db_path}")
        mem_before = process.memory_info().rss / (1024 * 1024)  # MB

        rank_memcpy_slices = []
        rank_kernel_slices = []
        rank_sync_slices = []
        rank_runtime_slices = []

        for bin_id in top_bins:
            bin_start_time = bin_edges[bin_id]
            bin_end_time = bin_edges[bin_id + 1]

            rank_memcpy_slices.append(load_single_table_for_bin(db_path, 'CUPTI_ACTIVITY_KIND_MEMCPY', bin_start_time, bin_end_time))
            rank_kernel_slices.append(load_single_table_for_bin(db_path, 'CUPTI_ACTIVITY_KIND_KERNEL', bin_start_time, bin_end_time))
            rank_sync_slices.append(load_single_table_for_bin(db_path, 'CUPTI_ACTIVITY_KIND_SYNCHRONIZATION', bin_start_time, bin_end_time))
            rank_runtime_slices.append(load_single_table_for_bin(db_path, 'CUPTI_ACTIVITY_KIND_RUNTIME', bin_start_time, bin_end_time))

        # Filter out empty DataFrames before concatenation
        rank_memcpy_slices = [df for df in rank_memcpy_slices if not df.empty]
        rank_kernel_slices = [df for df in rank_kernel_slices if not df.empty]
        rank_sync_slices = [df for df in rank_sync_slices if not df.empty]
        rank_runtime_slices = [df for df in rank_runtime_slices if not df.empty]

        memcpy_zoom = pd.concat(rank_memcpy_slices, ignore_index=True) if rank_memcpy_slices else pd.DataFrame()
        kernel_zoom = pd.concat(rank_kernel_slices, ignore_index=True) if rank_kernel_slices else pd.DataFrame()
        sync_zoom = pd.concat(rank_sync_slices, ignore_index=True) if rank_sync_slices else pd.DataFrame()
        runtime_zoom = pd.concat(rank_runtime_slices, ignore_index=True) if rank_runtime_slices else pd.DataFrame()
        
        conn_temp = sqlite3.connect(db_path)
        strings_df = pd.read_sql_query("SELECT id, value FROM StringIds", conn_temp)
        id_to_name_map = dict(zip(strings_df['id'], strings_df['value']))
        conn_temp.close()

        memcpy_zoom = assign_bins(memcpy_zoom, bin_edges)
        kernel_zoom = assign_bins(kernel_zoom, bin_edges)
        sync_zoom = assign_bins(sync_zoom, bin_edges)
        runtime_zoom = assign_bins(runtime_zoom, bin_edges)

        zoom_memcpy_stats.append(compute_memcpy_stats(memcpy_zoom, rank))
        
        conn_temp = sqlite3.connect(db_path)
        full_memcpy_df = pd.read_sql_query("SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_MEMCPY", conn_temp)
        full_kernel_df = pd.read_sql_query("SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL", conn_temp)
        conn_temp.close()

        zoom_stall_stats.append(compute_memory_stall(
            {'CUPTI_ACTIVITY_KIND_MEMCPY': full_memcpy_df, 'CUPTI_ACTIVITY_KIND_KERNEL': full_kernel_df},
            bin_edges,
            rank,
            zoom_bins=top_bins
        ))
        zoom_kernel_stats.append(compute_kernel_stats(kernel_zoom, rank))
        zoom_sync_stats.append(compute_sync_stats(sync_zoom, rank))
        zoom_runtime_stats.append(compute_runtime_stats(runtime_zoom, rank, string_ids=strings_df))

        # --- MODIFIED: Removed redundant filtering calls ---
        # The *_zoom DataFrames are already what we need.
        zoom_memcpy_events.append(memcpy_zoom)
        zoom_kernel_events.append(kernel_zoom)
        zoom_sync_events.append(sync_zoom)
        # For runtime, we still need to map the nameId to the actual name
        runtime_zoom['api_name'] = runtime_zoom['nameId'].map(id_to_name_map)
        zoom_runtime_events.append(runtime_zoom)

        mem_after = process.memory_info().rss / (1024 * 1024)
        delta_mem = mem_after - mem_before
        log_lines.append(f"[Zoom][Rank {rank}] Memory Δ: {delta_mem:+.2f} MB")
        log_lines.append(f"[Zoom][Rank {rank}] Rows: memcpy={len(memcpy_zoom)}, kernel={len(kernel_zoom)}, sync={len(sync_zoom)}, runtime={len(runtime_zoom)}")

    # Merge across ranks and save results
    pd.concat(zoom_memcpy_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "memory_copy_zoom_bins.csv"), index=False)
    pd.concat(zoom_stall_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "memory_stall_zoom_bins.csv"), index=False)
    pd.concat(zoom_kernel_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "kernel_duration_zoom_bins.csv"), index=False)
    pd.concat(zoom_sync_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "sync_metrics_zoom_bins.csv"), index=False)
    pd.concat(zoom_runtime_stats, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "runtime_api_zoom_bins.csv"), index=False)

    pd.concat(zoom_memcpy_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "memory_copy_events_zoom_bins.csv"), index=False)
    pd.concat(zoom_kernel_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "kernel_events_zoom_bins.csv"), index=False)
    pd.concat(zoom_sync_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "sync_events_zoom_bins.csv"), index=False)
    pd.concat(zoom_runtime_events, ignore_index=True).to_csv(os.path.join(CSV_OUTPUT_DIR, "runtime_events_zoom_bins.csv"), index=False)

    total_time = time.time() - t0
    log_lines.append(f"[Zoom] Total time: {total_time:.2f} seconds")

    with open(log_path, 'a') as f:
        f.write('\n'.join(log_lines) + '\n\n')

    print(f"[Zoom] Zoom-in completed in {total_time:.2f} seconds. Log saved.")
