import os
import pandas as pd
from utils.loader import load_single_table
from config import DB_PATHS, CSV_OUTPUT_DIR

def generate_insight_summary():
    print("[Insight] Generating descriptive insights...")

    # Load zoomed-in CSVs
    memcopy_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "memory_copy_zoom_bins.csv"))
    stall_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "memory_stall_zoom_bins.csv"))
    kernel_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "kernel_duration_zoom_bins.csv"))
    sync_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "sync_metrics_zoom_bins.csv"))
    runtime_df = pd.read_csv(os.path.join(CSV_OUTPUT_DIR, "runtime_api_zoom_bins.csv"))

    # Load lookup tables from any DB (rank 0 is fine)
    df_strings = load_single_table(DB_PATHS[0], "StringIds")
    df_gpu = load_single_table(DB_PATHS[0], "TARGET_INFO_GPU")
    df_sync_enum = load_single_table(DB_PATHS[0], "ENUM_CUPTI_SYNC_TYPE")

    id_to_gpu_name = dict(zip(df_gpu['id'], df_gpu['name']))
    id_to_string = dict(zip(df_strings['id'], df_strings['value']))
    id_to_sync_type = dict(zip(df_sync_enum['id'], df_sync_enum['label']))

    log_lines = []

    # === Memory Copy: top GPU by bytes transferred ===
    if 'deviceId' in memcopy_df.columns:
        memcopy_df['gpuName'] = memcopy_df['deviceId'].map(id_to_gpu_name)
        top_gpu_bytes = memcopy_df.groupby('gpuName')['sum_bytes'].sum().idxmax()
        log_lines.append(f"Top GPU by Memory Copy Bytes: {top_gpu_bytes}")
    else:
        log_lines.append("[Warning] deviceId missing in memory_copy_zoom_bins.csv")

    # === Memory Stall: top GPU by stall_mean ===
    if 'deviceId' in stall_df.columns:
        stall_df['gpuName'] = stall_df['deviceId'].map(id_to_gpu_name)
        top_gpu_stall = stall_df.groupby('gpuName')['stall_mean'].sum().idxmax()
        log_lines.append(f"Top GPU by Memory Stall Delay: {top_gpu_stall}")
    else:
        log_lines.append("[Warning] deviceId missing in memory_stall_zoom_bins.csv")

    # === Kernel: top kernel function ===
    if 'demangledName' in kernel_df.columns:
        kernel_df['kernelName'] = kernel_df['demangledName'].map(id_to_string)
        top_kernel = kernel_df.groupby('kernelName')['mean_kernel_dur'].sum().idxmax()
        log_lines.append(f"Top Kernel Function by Execution Time: {top_kernel}")
    else:
        log_lines.append("[Warning] demangledName missing in kernel_duration_zoom_bins.csv")

    # === Sync: top sync type by delay ===
    if 'syncType' in sync_df.columns:
        sync_df['syncTypeLabel'] = sync_df['syncType'].map(id_to_sync_type)
        top_sync = sync_df.groupby('syncTypeLabel')['mean_sync_dur'].sum().idxmax()
        log_lines.append(f"Top Synchronization Type by Delay: {top_sync}")
    else:
        log_lines.append("[Warning] syncType missing in sync_metrics_zoom_bins.csv")

    # === Runtime API: top API call by frequency ===
    if 'api_name' in runtime_df.columns:
        top_api = runtime_df.groupby('api_name')['runtime_call_count'].sum().idxmax()
        log_lines.append(f"Top Runtime API by Call Count: {top_api}")
    else:
        log_lines.append("[Warning] api_name missing in runtime_api_zoom_bins.csv")

    os.makedirs("results/logs", exist_ok=True)
    log_path = os.path.join("results/logs", "zoom_in_analysis_summary.txt")
    with open(log_path, 'a') as f:
        f.write("\n".join(log_lines))
        f.write("\n\n")

    print(f"[Insight] Saved zoom-in insight summary to {log_path}")

