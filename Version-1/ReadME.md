
# Parallel Performance Analytics Framework

## 📌 Overview

This project implements an MPI-parallel GPU performance analysis framework that processes massive CUPTI trace datasets from CUDA applications. It extracts and correlates multiple metrics—including kernel duration, memory stalls, synchronization delay, and runtime overhead—to identify performance bottlenecks at scale.

## 📂 Project Structure

```
.
├── driver.py                   Entry point: coordinates MPI pipeline
├── config.py                   Configuration file
├── metrics/                    Metric-specific analysis logic
│   ├── memory_stall.py
│   ├── kernel_duration.py
│   ├── synchronization_delay.py
│   ├── runtime_overhead.py
│   └── memory_metrics.py
├── utils/                      Helpers for DB loading, binning, mapping
│   ├── loader.py
│   └── time_binning.py
├── results/                    Output directory
│   ├── csv/                    Per-metric, per-bin statistics
│   ├── plots/                  Boxplots, heatmaps, correlation visuals
│   └── logs/                   Logs
├── merge/
│   ├── correlation_analysis.py                  
│   └── zoom_merge.py
├── analysis/
│   ├── insight.py                  
│   └── bin_deep_insight.py
├── datasets/                   Input SQLite traces (not provided here)
├── README.md
└── requirements.txt
```

## 🧪 Requirements

- Python 3.8+
- MPI (e.g., OpenMPI)
- Conda environment recommended

Create and activate the environment:
```bash
conda create -n analytics_env python=3.8
conda activate analytics_env
```

Install Python dependencies:
```bash
pip install -r requirements.txt
```

### Required Python packages:
- `mpi4py`
- `pandas`
- `sqlite3`
- `plotly`
- `matplotlib`
- `psutil`
- `seaborn`

## 🚀 How to Run

### 1. Set up your environment (e.g., on TACC):
```bash
module load python mpi
conda activate analytics_env
```

### 2. Run the framework using MPI:
```bash
mpirun -n 4 python driver.py 

## 📊 Output Files

- `results/csv/*.csv`: Per-bin and zoom-in metric statistics
- `results/plots/*.png`: Visualizations (boxplots, scatter plots, heatmaps)
- `results/logs/*.txt`: Debug and timing logs

## 🧠 Reproducibility

- Dataset: Four SQLite trace files (`rank_0.sqlite`, ..., `rank_3.sqlite`) from a CUDA benchmark on TACC’s Lonestar6.
- Bin size: 0.01s
- Metric correlations evaluated across top 5 variable bins.

## 🧩 Notes for Future Work

- Add OpenMP threading for hybrid parallelism
- Implement dynamic/adaptive binning
- Integrate anomaly detection for auto-flagging sync spikes
- Explore visualization dashboard using Plotly Dash

## 👨‍🔬 Authors

- Arpita Chowdhury  
- Akshay Reddy Gangula  
- Manoj Khanal  
- Meghashree Kulkarni  
(Department of Computer Science, Texas State University)

## Notes:
- We're still unsure why the top bin results vary between runs. I've saved the previous outputs in the backups/ folder, while the most recent results from our latest execution are stored in the results/ directory.
- We have run memory-stall.py and extract_top_bin.py seperately to get some extra insights. 
- At first, we tried to get data from raw tables, but it gives us Memory_error, so we opted the optimized way to get the top bins, and then only were able to get the results.
- We have to create a directory named 'datasets' in the parent directory to store all the datasets.