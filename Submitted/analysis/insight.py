# ==========================================
# File: analysis/insight.py
# Purpose: Summarize zoom-in insights (top contributors, deep bin analysis)
# ==========================================

import os
import pandas as pd
from utils.loader import load_single_table
from config import DB_PATHS, CSV_OUTPUT_DIR
from analysis.bin_deep_insight import run_deep_bin_insight

def generate_insight_summary():
    print("[Insight] Generating descriptive insights...")

    # Load per-bin stall summary
    stall_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "memory_stall_zoom_bins.csv"))

    #  Load event-level zoomed data (with duration, deviceId, etc.)
    memcopy_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "memory_copy_events_zoom_bins.csv"))
    kernel_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "kernel_events_zoom_bins.csv"))
    sync_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "sync_events_zoom_bins.csv"))
    runtime_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "runtime_events_zoom_bins.csv"))

    # Lookup tables
    df_strings = load_single_table(DB_PATHS[0], "StringIds")
    df_gpu = load_single_table(DB_PATHS[0], "TARGET_INFO_GPU")
    df_sync_enum = load_single_table(DB_PATHS[0], "ENUM_CUPTI_SYNC_TYPE")

    id_to_gpu_name = dict(zip(df_gpu['id'], df_gpu['name']))
    id_to_string = dict(zip(df_strings['id'], df_strings['value']))
    id_to_sync_type = dict(zip(df_sync_enum['id'], df_sync_enum['label']))

    log_lines = []

    # Top GPU by total memory copy
    if 'deviceId' in memcopy_df.columns and 'bytes' in memcopy_df.columns:
        memcopy_df['gpuName'] = memcopy_df['deviceId'].map(id_to_gpu_name)
        top_gpu_bytes = memcopy_df.groupby('gpuName')['bytes'].sum().idxmax()
        log_lines.append(f"Top GPU by Memory Copy Bytes: {top_gpu_bytes}")
    else:
        log_lines.append("[Warning] 'bytes' or 'deviceId' missing in memory_copy_events_zoom_bins.csv")

    # Top GPU by memory stall
    if 'deviceId' in stall_df.columns:
        stall_df['gpuName'] = stall_df['deviceId'].map(id_to_gpu_name)
        top_gpu_stall = stall_df.groupby('gpuName')['stall_mean'].sum().idxmax()
        log_lines.append(f"Top GPU by Memory Stall Delay: {top_gpu_stall}")
    else:
        log_lines.append("[Warning] deviceId missing in memory_stall_zoom_bins.csv")

    # Top kernel by duration
    if 'demangledName' in kernel_df.columns:
        kernel_df['kernelName'] = kernel_df['demangledName'].map(id_to_string)
        top_kernel = kernel_df.groupby('kernelName')['duration'].sum().idxmax()
        log_lines.append(f"Top Kernel Function by Execution Time: {top_kernel}")
    else:
        log_lines.append("[Warning] demangledName missing in kernel_events_zoom_bins.csv")

    # Top sync type
    if 'syncType' in sync_df.columns:
        sync_df['syncTypeLabel'] = sync_df['syncType'].map(id_to_sync_type)
        top_sync = sync_df.groupby('syncTypeLabel')['duration'].sum().idxmax()
        log_lines.append(f"Top Synchronization Type by Delay: {top_sync}")
    else:
        log_lines.append("[Warning] syncType missing in sync_events_zoom_bins.csv")

    # Top runtime API
    if 'api_name' in runtime_df.columns:
        top_api = runtime_df.groupby('api_name')['duration'].count().idxmax()
        log_lines.append(f"Top Runtime API by Call Count: {top_api}")
    else:
        log_lines.append("[Warning] api_name missing in runtime_events_zoom_bins.csv")

    os.makedirs("results/logs", exist_ok=True)
    log_path = os.path.join("results/logs", "zoom_in_analysis_summary.txt")
    with open(log_path, 'a') as f:
        f.write("\n".join(log_lines))
        f.write("\n\n")

    print(f"[Insight] Saved zoom-in insight summary to {log_path}")

    if 'bin' in stall_df.columns:
        top_bin_id = stall_df['bin'].value_counts().idxmax()
        run_deep_bin_insight(
            mem_df=memcopy_df,
            sync_df=sync_df,
            kern_df=kernel_df,
            top_bin=top_bin_id,
            string_map=id_to_string,
            gpu_map=id_to_gpu_name,
            sync_type_map=id_to_sync_type
        )

