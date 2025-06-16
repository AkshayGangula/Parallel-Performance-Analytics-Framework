import os
import pandas as pd
import matplotlib.pyplot as plt
from config import PLOT_OUTPUT_DIR

def run_deep_bin_insight(mem_df, sync_df, kern_df, top_bin, string_map, gpu_map, sync_type_map):
    # Filter each dataframe to the selected bin
    mem_bin = mem_df[mem_df['bin'] == top_bin]
    sync_bin = sync_df[sync_df['bin'] == top_bin]
    kern_bin = kern_df[kern_df['bin'] == top_bin]

    # Compute basic stats
    corr_inputs = pd.DataFrame({
        'std_mem_bytes': [mem_bin['bytes'].std()],
        'std_sync_dur': [sync_bin['duration'].std()],
        'std_kernel_dur': [kern_bin['duration'].std()]
    })

    # Compute correlations between stds
    mem_std = mem_bin['bytes'].std()
    sync_std = sync_bin['duration'].std()
    kern_std = kern_bin['duration'].std()
    corr_mem_sync = mem_bin['bytes'].corr(sync_bin['duration']) if not mem_bin.empty and not sync_bin.empty else None
    corr_mem_kern = mem_bin['bytes'].corr(kern_bin['duration']) if not mem_bin.empty and not kern_bin.empty else None
    corr_sync_kern = sync_bin['duration'].corr(kern_bin['duration']) if not sync_bin.empty and not kern_bin.empty else None

    # Identify top contributors
    top_gpu = None
    if 'deviceId' in mem_bin.columns and not mem_bin.empty:
        top_gpu_id = mem_bin.groupby('deviceId')['bytes'].sum().idxmax()
        top_gpu = gpu_map.get(top_gpu_id, f"GPU-{top_gpu_id}")

    top_kernel = None
    if 'demangledName' in kern_bin.columns and not kern_bin.empty:
        top_kernel_id = kern_bin.groupby('demangledName')['duration'].sum().idxmax()
        top_kernel = string_map.get(top_kernel_id, f"Kernel-{top_kernel_id}")

    top_sync_type = None
    if 'syncType' in sync_bin.columns and not sync_bin.empty:
        top_sync_id = sync_bin.groupby('syncType')['duration'].sum().idxmax()
        top_sync_type = sync_type_map.get(top_sync_id, f"SyncType-{top_sync_id}")

    # Save results to log
    os.makedirs("results/logs", exist_ok=True)
    log_path = os.path.join("results/logs", "zoom_in_analysis_summary.txt")
    with open(log_path, 'a') as f:
        f.write(f"=== Deep Insight for Bin {top_bin} ===\n")
        if corr_mem_sync is not None:
            f.write(f"Corr(memcpy std, sync std): {corr_mem_sync:.3f}\n")
        if corr_mem_kern is not None:
            f.write(f"Corr(memcpy std, kernel std): {corr_mem_kern:.3f}\n")
        if corr_sync_kern is not None:
            f.write(f"Corr(sync std, kernel std): {corr_sync_kern:.3f}\n")
        if top_gpu:
            f.write(f"Top GPU by Memcpy Bytes: {top_gpu}\n")
        if top_kernel:
            f.write(f"Top Kernel by Duration: {top_kernel}\n")
        if top_sync_type:
            f.write(f"Top Sync Type by Duration: {top_sync_type}\n")
        f.write("\n")

