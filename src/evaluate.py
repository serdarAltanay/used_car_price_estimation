"""Metrics in GBP and errors by group."""
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def to_gbp(log_price):
    """log(price) -> GBP; applied before any metric is computed."""
    return np.exp(np.asarray(log_price, dtype=np.float64))


def regression_metrics(y_true, y_pred):
    """MAE, RMSE, MAPE (%) and R2 on the GBP scale."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "MAPE": float(100 * np.mean(np.abs(y_true - y_pred) / y_true)),
        "R2": r2_score(y_true, y_pred),
    }


PRICE_BINS = [0, 10_000, 20_000, 30_000, 50_000, np.inf]
PRICE_LABELS = ["<10k", "10k-20k", "20k-30k", "30k-50k", "50k+"]
AGE_BINS = [-1, 1, 3, 6, 10, np.inf]
AGE_LABELS = ["0-1", "2-3", "4-6", "7-10", "11+"]


def add_groups(df):
    """Add price_range (true price) and age_group columns."""
    out = df.copy()
    out["price_range"] = pd.cut(out["price"], PRICE_BINS, labels=PRICE_LABELS, right=False)
    out["age_group"] = pd.cut(out["age"], AGE_BINS, labels=AGE_LABELS)
    return out


def error_by_group(df, pred, group_col):
    """Number of cars, MAE and MAPE per group."""
    tmp = pd.DataFrame({"group": df[group_col].reset_index(drop=True),
                        "true": df["price"].to_numpy(dtype=np.float64),
                        "pred": np.asarray(pred, dtype=np.float64)})
    tmp["abs_err"] = (tmp["true"] - tmp["pred"]).abs()
    tmp["ape"] = 100 * tmp["abs_err"] / tmp["true"]
    g = tmp.groupby("group", observed=True)
    return pd.DataFrame({"n": g.size(), "MAE": g["abs_err"].mean(), "MAPE": g["ape"].mean()})


def slug(name):
    """'Random Forest' -> 'random_forest'."""
    return name.lower().replace(" ", "_").replace("-", "_")
