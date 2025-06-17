# config.py

# ==== Paths ====
CSV_OUTPUT_DIR = "results/csv"
PLOT_OUTPUT_DIR = "results/plots"

# ==== SQLite Dataset Paths ====
DB_PATHS = [
    "datasets/rank_0.sqlite",  
    "datasets/rank_1.sqlite",
    "datasets/rank_2.sqlite",
    "datasets/rank_3.sqlite",
]

# ==== Binning Parameters ====
BIN_WIDTH = 10_000_000  # 0.01 seconds in nanoseconds

# ==== Analysis Parameters ====
TOP_K = 5  # Number of top bins to zoom in on based on variability

# ==== Plotting Options (optional) ====
ENABLE_PLOTTING = True  # Set to False to disable visualization during run
