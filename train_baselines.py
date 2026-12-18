"""Linear Regression and Random Forest (5 seeds), evaluated on the validation set."""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd

from config import PRED_DIR, RESULTS_DIR
from data import load_splits, make_matrices
from evaluate import regression_metrics, slug, to_gbp
from models import BASELINE_RUNS, make_baseline

METRICS = ["MAE", "RMSE", "MAPE", "R2"]


def pred_column(seed):
    return "pred_price" if seed is None else f"seed{seed}"


def main():
    train, val, _test = load_splits()
    pre, (X_train, X_val), (y_train, _y_val) = make_matrices(train, val)
    print(f"Inputs after preprocessing: {X_train.shape[1]} columns | "
          f"train {len(X_train):,} rows | validation {len(X_val):,} rows\n")

    rows, preds, importances = [], {}, []
    for name, seed in BASELINE_RUNS:
        start = time.perf_counter()
        model = make_baseline(name, seed).fit(X_train, y_train)
        seconds = time.perf_counter() - start
        for part, X, df in (("train", X_train, train), ("val", X_val, val)):
            pred = to_gbp(model.predict(X))
            rows.append({"model": name, "seed": seed, "split": part,
                         **regression_metrics(df["price"], pred),
                         "train_seconds": round(seconds, 1)})
            if part == "val":
                preds.setdefault(name, {})[pred_column(seed)] = pred
        if hasattr(model, "feature_importances_"):
            importances.append(model.feature_importances_)
        del model  # a forest needs about 2 GB of memory
        label = name if seed is None else f"{name} seed {seed}"
        print(f"{label:22s} trained in {seconds:5.1f} s", flush=True)

    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for name, columns in preds.items():
        pd.DataFrame(columns).to_csv(PRED_DIR / f"val_{slug(name)}.csv", index=False)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS_DIR / "metrics_baselines.csv", index=False)
    summary = metrics.groupby(["model", "split"])[METRICS].agg(["mean", "std"])
    print()
    print(summary.to_string(float_format=lambda v: f"{v:,.4f}"))

    importance = (pd.Series(np.mean(importances, axis=0), index=pre.get_feature_names_out())
                  .sort_values(ascending=False))
    importance.head(20).rename("importance").to_csv(RESULTS_DIR / "rf_feature_importance.csv")
    print("\nTop 10 Random Forest inputs (mean of the 5 forests):")
    print(importance.head(10).to_string(float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
