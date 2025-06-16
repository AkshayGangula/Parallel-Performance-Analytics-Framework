import os
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from config import PLOT_OUTPUT_DIR

def plot_zoomed_metric_boxplots():
    """
    Boxplots for zoomed stall, memcpy, kernel, sync, runtime metrics.
    """
    print("[Plot] Zoomed metric boxplot...")

    memcpy_df = pd.read_csv("results/csv/memory_copy_zoom_bins.csv")
    stall_df = pd.read_csv("results/csv/memory_stall_zoom_bins.csv")
    kernel_df = pd.read_csv("results/csv/kernel_duration_zoom_bins.csv")
    sync_df = pd.read_csv("results/csv/sync_metrics_zoom_bins.csv")
    runtime_df = pd.read_csv("results/csv/runtime_api_zoom_bins.csv")

    merged = memcpy_df.merge(stall_df, on=["bin", "rank"]) \
                      .merge(kernel_df, on=["bin", "rank"]) \
                      .merge(sync_df, on=["bin", "rank"]) \
                      .merge(runtime_df, on=["bin", "rank"])

    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)
    metric_cols = ["mean_mem_dur", "stall_mean", "mean_kernel_dur", "mean_sync_dur", "runtime_avg_duration"]
    labels = ["Memcpy Duration", "Stall Delay", "Kernel Duration", "Sync Delay", "Runtime Overhead"]

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=merged[metric_cols])
    plt.xticks(ticks=range(len(labels)), labels=labels)
    plt.title("Zoomed Metric Distribution Across Top Bins")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, "zoomed_metrics_boxplot.png"))
    plt.close()

def plot_stall_vs_kernel():
    """
    Scatter plot: stall_mean vs kernel_mean colored by rank.
    """
    print("[Plot] Stall vs Kernel scatter...")

    stall_df = pd.read_csv("results/csv/memory_stall_zoom_bins.csv")
    kernel_df = pd.read_csv("results/csv/kernel_duration_zoom_bins.csv")
    merged = stall_df.merge(kernel_df, on=["bin", "rank"])

    plt.figure(figsize=(6, 6))
    sns.scatterplot(data=merged, x="stall_mean", y="mean_kernel_dur", hue="rank", palette="tab10")
    plt.title("Stall Mean vs Kernel Mean (Zoom Bins)")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, "stall_vs_kernel_scatter.png"))
    plt.close()

def plot_bin_variability(metric_df: pd.DataFrame, metric_col: str, title: str, filename: str):
    """
    Plot metric variability across bins (lineplot).
    """
    print(f"[Plot] Variability lineplot: {metric_col}")

    plt.figure(figsize=(10, 4))
    sns.lineplot(data=metric_df, x="bin", y=metric_col)
    plt.title(title)
    plt.xlabel("Time Bin")
    plt.ylabel(metric_col)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, filename))
    plt.close()

def plot_metric_per_rank(metric_df: pd.DataFrame, metric_col: str, title: str, filename: str):
    """
    Boxplot of given metric per rank.
    """
    print(f"[Plot] Per-rank metric boxplot: {metric_col}")

    plt.figure(figsize=(8, 6))
    sns.boxplot(data=metric_df, x="rank", y=metric_col)
    plt.title(title)
    plt.xlabel("MPI Rank")
    plt.ylabel(metric_col)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, filename))
    plt.close()

def plot_top_bins_boxplots(merged_df: pd.DataFrame, top_bins: list, metric_col: str, title_prefix: str, filename_prefix: str):
    """
    Create boxplots per top bin for a specific metric across ranks.
    """
    os.makedirs(PLOT_OUTPUT_DIR, exist_ok=True)

    for bin_id in top_bins:
        bin_data = merged_df[merged_df["bin"] == bin_id]
        values = bin_data[metric_col].dropna()

        plt.figure(figsize=(6, 5))
        sns.boxplot(y=values)
        mean = values.mean()
        std = values.std()
        plt.title(f"{title_prefix} - Bin {bin_id}\nμ={mean:.2f}, σ={std:.2f}")
        plt.ylabel(metric_col)
        plt.tight_layout()

        filename = f"{filename_prefix}_bin_{bin_id}.png"
        plt.savefig(os.path.join(PLOT_OUTPUT_DIR, filename))
        plt.close()

def plot_sync_type_boxplot(sync_df, bin_id):
    """
    Boxplot of sync delay by syncType for a selected bin.
    """
    df = sync_df[sync_df['bin'] == bin_id]
    if df.empty or 'syncType' not in df.columns:
        return

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x='syncType', y='duration')
    plt.title(f"Sync Delay by SyncType (Bin {bin_id})")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, f"sync_type_boxplot_bin_{bin_id}.png"))
    plt.close()

def plot_gpu_memcpy_boxplot(mem_df, bin_id):
    """
    Boxplot of memcpy bytes by GPU for a selected bin.
    """
    df = mem_df[mem_df['bin'] == bin_id]
    if df.empty or 'gpuName' not in df.columns:
        return

    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x='gpuName', y='bytes')
    plt.title(f"Memcpy Bytes by GPU (Bin {bin_id})")
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, f"memcpy_gpu_boxplot_bin_{bin_id}.png"))
    plt.close()

def plot_kernel_duration_boxplot(kernel_df, bin_id):
    """
    Boxplot of kernel duration by demangled kernel name for a selected bin.
    """
    df = kernel_df[kernel_df['bin'] == bin_id]
    if df.empty or 'kernelName' not in df.columns:
        return

    plt.figure(figsize=(10, 6))
    sns.boxplot(data=df, x='kernelName', y='duration')
    plt.xticks(rotation=45, ha='right')
    plt.title(f"Kernel Duration by Kernel Name (Bin {bin_id})")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, f"kernel_boxplot_bin_{bin_id}.png"))
    plt.close()

def plot_stall_vs_kernel_boxplot(mem_df, kernel_df, bin_id):
    """
    Compare memory stall vs kernel duration in a selected bin.
    """
    mem = mem_df[mem_df['bin'] == bin_id]
    kern = kernel_df[kernel_df['bin'] == bin_id]
    if mem.empty or kern.empty:
        return

    plt.figure(figsize=(6, 5))
    plt.boxplot([mem['duration'], kern['duration']], labels=['Mem Stall', 'Kernel Dur'])
    plt.title(f"Stall vs Kernel Duration (Bin {bin_id})")
    plt.tight_layout()
    plt.savefig(os.path.join(PLOT_OUTPUT_DIR, f"stall_kernel_boxplot_bin_{bin_id}.png"))
    plt.close()

def visualize_all(merged_df: pd.DataFrame, top_bins: list):
    """
    Run all visualizations at once.
    """
    print("[Plot] Running full visualization pipeline...")

    plot_zoomed_metric_boxplots()
    plot_stall_vs_kernel()

    # Per-rank boxplots
    plot_metric_per_rank(merged_df, "mean_mem_dur", "Memcpy Duration per Rank", "memcpy_per_rank.png")
    plot_metric_per_rank(merged_df, "stall_mean", "Stall Delay per Rank", "stall_per_rank.png")
    plot_metric_per_rank(merged_df, "mean_kernel_dur", "Kernel Duration per Rank", "kernel_per_rank.png")

    # Top bin boxplots
    plot_top_bins_boxplots(merged_df, top_bins, "mean_mem_dur", "Memcpy Duration", "memcpy_boxplot")
    plot_top_bins_boxplots(merged_df, top_bins, "stall_mean", "Memory Stall Delay", "stall_boxplot")
    plot_top_bins_boxplots(merged_df, top_bins, "mean_kernel_dur", "Kernel Duration", "kernel_boxplot")
    plot_top_bins_boxplots(merged_df, top_bins, "mean_sync_dur", "Sync Delay", "sync_boxplot")
    plot_top_bins_boxplots(merged_df, top_bins, "runtime_avg_duration", "Runtime API Overhead", "runtime_boxplot")

    print("[Plot] Visualization pipeline complete.")

