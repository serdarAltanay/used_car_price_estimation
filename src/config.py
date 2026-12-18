"""Project settings: paths, data split, features and models."""
import os
from pathlib import Path

# paths
ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = ROOT / "data" / "raw"
PROCESSED_DIR = ROOT / "data" / "processed"
CLEAN_FILE = PROCESSED_DIR / "cars_clean.csv"
RESULTS_DIR = ROOT / "results"
FIG_DIR = RESULTS_DIR / "figures"
PRED_DIR = RESULTS_DIR / "predictions"
HIST_DIR = RESULTS_DIR / "histories"
TUNE_DIR = RESULTS_DIR / "tuning"

# data (cclass, focus and the "unclean" files are not used: same cars as merc and ford)
BRAND_FILES = {
    "audi": "Audi",
    "bmw": "BMW",
    "ford": "Ford",
    "hyundi": "Hyundai",
    "merc": "Mercedes",
    "skoda": "Skoda",
    "toyota": "Toyota",
    "vauxhall": "Vauxhall",
    "vw": "Volkswagen",
}

REFERENCE_YEAR = 2020  # data collected in 2020, age = 2020 - year
MIN_YEAR = 1990
MIN_MPG = 15.0

# 70/15/15 split, stratified by brand
SPLIT_SEED = 42
TRAIN_FRAC, VAL_FRAC, TEST_FRAC = 0.70, 0.15, 0.15

# features
CATEGORICAL = ["brand", "model", "transmission", "fuelType"]  # one-hot
NUMERIC = ["age", "log_mileage", "tax", "mpg", "engineSize"]   # standardized
TARGET_LOG = "log_price"
TARGET = "price"

MIN_CATEGORY_COUNT = 10  # rarer categories share one "infrequent" column

# models (max_features, min_samples_leaf, lr and batch_size were chosen with tune.py)
RF_PARAMS = dict(n_estimators=300, max_features=0.2, min_samples_leaf=1,
                 n_jobs=-1, random_state=SPLIT_SEED)

ANN_SEEDS = [0, 1, 2, 3, 4]
RF_SEEDS = ANN_SEEDS
ANN_CONFIGS = {
    "MLP-A": dict(hidden=(32,), dropout=0.0, lr=1e-3, batch_size=256),
    "MLP-B": dict(hidden=(128, 64, 32), dropout=0.2, lr=3e-4, batch_size=128),
}
MAX_EPOCHS = 1000  # upper limit, early stopping ends training earlier
PATIENCE = 20

# the networks are small: parallel runs on the CPU are faster than the GPU
N_WORKERS = max(1, (os.cpu_count() or 2) // 2)

# tuning grid (tune.py, validation set only)
TUNE_SEEDS = [0, 1, 2]
TUNE_LR = {"MLP-A": [3e-4, 1e-3, 3e-3],
           "MLP-B": [1e-4, 3e-4, 1e-3, 3e-3]}
TUNE_BATCH = [128, 256, 512]
TUNE_RF = dict(max_features=[0.1, 0.2, 0.33, 0.5, 1.0], min_samples_leaf=[1, 3, 5])
