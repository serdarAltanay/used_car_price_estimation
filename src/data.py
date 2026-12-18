"""Loading, cleaning, splitting and preprocessing of the data.

Cleaning only uses fixed thresholds; everything learned from the data is fitted on the
training split.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from config import (BRAND_FILES, CATEGORICAL, CLEAN_FILE, MIN_CATEGORY_COUNT, MIN_MPG,
                    MIN_YEAR, NUMERIC, RAW_DIR, REFERENCE_YEAR, SPLIT_SEED, TARGET_LOG,
                    TEST_FRAC, TRAIN_FRAC, VAL_FRAC)


def load_raw(raw_dir=RAW_DIR):
    """Read the nine brand files into one table."""
    frames = []
    for file_name, brand in BRAND_FILES.items():
        df = pd.read_csv(raw_dir / f"{file_name}.csv")
        df = df.rename(columns={"tax(£)": "tax"})  # hyundi.csv uses another header
        df.insert(0, "brand", brand)
        frames.append(df)
    df = pd.concat(frames, ignore_index=True)
    df["model"] = df["model"].str.strip()  # names start with a space
    return df


def clean(df):
    """Remove invalid rows. Returns the data and a list of (rule, removed, left)."""
    report = [("Raw data: nine brand files merged", None, len(df))]

    def drop(rule, remove_mask):
        nonlocal df
        report.append((rule, int(remove_mask.sum()), int((~remove_mask).sum())))
        df = df.loc[~remove_mask]

    drop("Missing value (NaN) in any column",
         df.isna().any(axis=1))
    drop("Exact duplicate listing (all columns identical)",
         df.duplicated(keep="first"))
    drop(f"Impossible year: after {REFERENCE_YEAR} (collection year) or before {MIN_YEAR}",
         (df["year"] > REFERENCE_YEAR) | (df["year"] < MIN_YEAR))
    drop("engineSize = 0 for a non-electric car (engine size missing)",
         (df["engineSize"] == 0) & (df["fuelType"] != "Electric"))
    drop(f"mpg < {MIN_MPG:g} (implausible fuel economy, e.g. 0.3 or 1.1 mpg)",
         df["mpg"] < MIN_MPG)
    return df.reset_index(drop=True), report


def add_features(df):
    """Add age, log mileage and log price."""
    df = df.copy()
    df["age"] = REFERENCE_YEAR - df["year"]
    df["log_mileage"] = np.log1p(df["mileage"])
    df[TARGET_LOG] = np.log(df["price"])
    return df


def split(df, seed=SPLIT_SEED):
    """70/15/15 split stratified by brand (70/30, then 30 -> 15/15)."""
    train, rest = train_test_split(df, train_size=TRAIN_FRAC, stratify=df["brand"],
                                   random_state=seed)
    val, test = train_test_split(rest, train_size=VAL_FRAC / (VAL_FRAC + TEST_FRAC),
                                 stratify=rest["brand"], random_state=seed)
    out = df.copy()
    out["split"] = "train"
    out.loc[val.index, "split"] = "val"
    out.loc[test.index, "split"] = "test"
    return out


def load_splits(path=CLEAN_FILE):
    """Return the train, validation and test parts."""
    df = pd.read_csv(path)
    parts = [df[df["split"] == s].reset_index(drop=True) for s in ("train", "val", "test")]
    return tuple(parts)


def make_preprocessor():
    """One-hot encoding for categorical, StandardScaler for numeric columns."""
    onehot = OneHotEncoder(handle_unknown="infrequent_if_exist",
                           min_frequency=MIN_CATEGORY_COUNT, sparse_output=False)
    return ColumnTransformer([("cat", onehot, CATEGORICAL),
                              ("num", StandardScaler(), NUMERIC)])


def make_matrices(train, *others):
    """Fit the preprocessor on train only and transform all parts (y = log price)."""
    pre = make_preprocessor()
    xs = [pre.fit_transform(train).astype(np.float32)]
    xs += [pre.transform(part).astype(np.float32) for part in others]
    ys = [part[TARGET_LOG].to_numpy(np.float32) for part in (train, *others)]
    return pre, xs, ys
