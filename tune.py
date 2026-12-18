"""Tune the models on the validation set (the test set is not used).

Random Forest: max_features x min_samples_leaf. MLPs: learning rate x batch size, 3 seeds
per setting. The setting with the lowest validation loss (MSE of log price) is chosen.
Saved runs in results/tuning/ are skipped on the next call (--fresh starts again).
"""
import argparse
import json
import sys
import time
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from config import (ANN_CONFIGS, MAX_EPOCHS, N_WORKERS, RF_PARAMS, TUNE_BATCH,
                    TUNE_DIR, TUNE_LR, TUNE_RF, TUNE_SEEDS)
from data import load_splits, make_matrices
from evaluate import regression_metrics, to_gbp
from experiment import run_parallel

RF_FILE = TUNE_DIR / "rf_grid.csv"
RUNS_FILE = TUNE_DIR / "mlp_runs.csv"
GRID_NOTE = ("The first grid used learning rates 0.0003, 0.001 and 0.003 for both MLPs and "
             "max_features 0.33, 0.5 and 1 for the Random Forest. When the best learning rate "
             "or max_features was the smallest value tried, a smaller value was added and the "
             "search was run again: learning rate 0.0001 for MLP-B (in the first grid a smaller "
             "learning rate was better at every batch size), max_features 0.2 and then 0.1 for "
             "the Random Forest. Batch sizes below 128 were not tried: they make training much "
             "slower, and at MLP-B's best learning rate the three batch sizes gave overlapping "
             "results (the differences between seeds were as large as those between batch "
             "sizes). min_samples_leaf cannot be smaller than 1.")


def rf_key(row):
    return round(float(row["max_features"]), 6), int(row["min_samples_leaf"])


def mlp_key(row):
    return row["name"], round(float(row["lr"]), 9), int(row["batch_size"]), int(row["seed"])


def load_saved(path, key, wanted, fresh):
    """Saved rows that belong to the current grid."""
    if fresh or not path.exists():
        return []
    return [row for row in pd.read_csv(path).to_dict("records") if key(row) in wanted]


def tune_random_forest(fresh):
    settings = [{"max_features": f, "min_samples_leaf": leaf}
                for f, leaf in product(TUNE_RF["max_features"], TUNE_RF["min_samples_leaf"])]
    rows = load_saved(RF_FILE, rf_key, {rf_key(s) for s in settings}, fresh)
    done = {rf_key(row) for row in rows}
    todo = [s for s in settings if rf_key(s) not in done]
    print(f"{len(rows)} settings already saved, {len(todo)} to run", flush=True)
    if todo:
        train, val, _test = load_splits()
        _pre, (X_train, X_val), (y_train, y_val) = make_matrices(train, val)
    for s in todo:
        start = time.perf_counter()
        pred_log = RandomForestRegressor(**{**RF_PARAMS, **s}).fit(X_train, y_train).predict(X_val)
        metrics = regression_metrics(val["price"], to_gbp(pred_log))
        rows.append({**s, "val_loss": float(np.mean((pred_log - y_val) ** 2)),
                     **{f"val_{k}": v for k, v in metrics.items()},
                     "train_seconds": round(time.perf_counter() - start, 1)})
        pd.DataFrame(rows).to_csv(RF_FILE, index=False)
        r = rows[-1]
        print(f"RF max_features={s['max_features']:<4} min_samples_leaf={s['min_samples_leaf']}: "
              f"val loss {r['val_loss']:.5f} | MAPE {r['val_MAPE']:.2f}% | "
              f"{r['train_seconds']:.0f} s", flush=True)
    rf = pd.DataFrame(rows).sort_values(["max_features", "min_samples_leaf"])
    rf.to_csv(RF_FILE, index=False)
    return rf.reset_index(drop=True)


def tune_mlps(fresh):
    jobs = [dict(name=name, hidden=cfg["hidden"], dropout=cfg["dropout"], lr=lr,
                 batch_size=batch, seed=seed)
            for name, cfg in ANN_CONFIGS.items()
            for batch, lr, seed in product(TUNE_BATCH, TUNE_LR[name], TUNE_SEEDS)]
    saved_runs = load_saved(RUNS_FILE, mlp_key, {mlp_key(j) for j in jobs}, fresh)
    done = {mlp_key(row) for row in saved_runs}
    todo = [j for j in jobs if mlp_key(j) not in done]
    # slowest runs first
    todo.sort(key=lambda j: (j["name"] != "MLP-B", j["lr"], j["batch_size"]))
    print(f"{len(saved_runs)} runs already saved, {len(todo)} to run"
          + (f" ({min(N_WORKERS, len(todo))} at the same time, one CPU thread each)"
             if todo else ""), flush=True)

    def progress(r, done_now, total):
        saved_runs.append(r)
        pd.DataFrame(saved_runs).to_csv(RUNS_FILE, index=False)
        print(f"[{done_now:2d}/{total}] {r['name']} lr={r['lr']:g} batch={r['batch_size']} "
              f"seed={r['seed']}: val loss {r['val_loss']:.5f} | MAPE {r['val_MAPE']:.2f}% | "
              f"best epoch {r['best_epoch']}/{r['epochs_run']} | {r['train_seconds']:.0f} s",
              flush=True)

    if todo:
        run_parallel(todo, N_WORKERS, progress)
    runs = pd.DataFrame(saved_runs).sort_values(["name", "batch_size", "lr", "seed"])
    runs.to_csv(RUNS_FILE, index=False)
    grid = (runs.groupby(["name", "lr", "batch_size"])
            .agg(val_loss=("val_loss", "mean"), val_loss_std=("val_loss", "std"),
                 val_MAE=("val_MAE", "mean"), val_MAPE=("val_MAPE", "mean"),
                 val_R2=("val_R2", "mean"), train_MAPE=("train_MAPE", "mean"),
                 best_epoch=("best_epoch", "mean"),
                 runs_at_max_epochs=("epochs_run", lambda e: int((e >= MAX_EPOCHS).sum())),
                 minutes_per_run=("train_seconds", lambda s: s.mean() / 60))
            .reset_index())
    return runs.reset_index(drop=True), grid


def md_table(df, columns, formats):
    lines = ["| " + " | ".join(columns) + " |", "|" + "---:|" * len(columns)]
    for _, row in df.iterrows():
        lines.append("| " + " | ".join(formats[c](row[c]) if c in formats else str(row[c])
                                       for c in columns) + " |")
    return lines


def values(seq):
    return ", ".join(f"{v:g}" for v in seq)


def main():
    parser = argparse.ArgumentParser(description="Tune all models on the validation set.")
    parser.add_argument("--fresh", action="store_true",
                        help="ignore the runs saved in results/tuning/ and start again")
    fresh = parser.parse_args().fresh
    TUNE_DIR.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()

    print("Random Forest grid (all CPU cores)")
    rf = tune_random_forest(fresh)
    best_rf = rf.loc[rf["val_loss"].idxmin()]

    print("\nMLP grid")
    _runs, grid = tune_mlps(fresh)
    grid.to_csv(TUNE_DIR / "mlp_grid.csv", index=False)
    best_mlp = grid.loc[grid.groupby("name")["val_loss"].idxmin()].set_index("name")

    best = {"Random Forest": {"max_features": float(best_rf["max_features"]),
                              "min_samples_leaf": int(best_rf["min_samples_leaf"])}}
    for name, row in best_mlp.iterrows():
        best[name] = {"lr": float(row["lr"]), "batch_size": int(row["batch_size"])}
    (TUNE_DIR / "best_settings.json").write_text(json.dumps(best, indent=2), encoding="utf-8")

    as_int = lambda v: f"{int(v)}"
    f = {"val_loss": lambda v: f"{v:.5f}", "val_loss_std": lambda v: f"{v:.5f}",
         "val_MAE": lambda v: f"{v:,.0f}", "val_MAPE": lambda v: f"{v:.2f}",
         "val_R2": lambda v: f"{v:.4f}", "train_MAPE": lambda v: f"{v:.2f}",
         "best_epoch": lambda v: f"{v:.0f}", "minutes_per_run": lambda v: f"{v:.1f}",
         "train_seconds": lambda v: f"{v:.0f}", "lr": lambda v: f"{v:g}",
         "max_features": lambda v: f"{v:g}", "min_samples_leaf": as_int,
         "batch_size": as_int, "runs_at_max_epochs": as_int}
    lines = ["# Tuning on the validation set", "",
             "Generated by `tune.py`. Only the training and validation parts are used; the test "
             "set is untouched.",
             "Choice rule: the lowest validation loss = MSE of log(price) on the validation part. "
             "MAE in £, MAPE in %.", "", GRID_NOTE, "",
             "## Random Forest (300 trees)", "",
             f"Values tried: max_features {values(TUNE_RF['max_features'])}; "
             f"min_samples_leaf {values(TUNE_RF['min_samples_leaf'])}.", ""]
    lines += md_table(rf.sort_values("val_loss"),
                      ["max_features", "min_samples_leaf", "val_loss", "val_MAE", "val_MAPE",
                       "val_R2", "train_seconds"], f)
    lines += ["", f"Chosen: max_features = {best_rf['max_features']:g}, "
              f"min_samples_leaf = {int(best_rf['min_samples_leaf'])}.", ""]
    for name in ANN_CONFIGS:
        part = grid[grid["name"] == name].sort_values("val_loss")
        lines += [f"## {name} (mean of {len(TUNE_SEEDS)} seeds)", "",
                  f"Values tried: learning rate {values(TUNE_LR[name])}; batch size "
                  f"{values(TUNE_BATCH)}. A run stops after {MAX_EPOCHS} epochs at the latest "
                  f"(runs_at_max_epochs counts the runs that reached this limit).", ""]
        lines += md_table(part, ["lr", "batch_size", "val_loss", "val_loss_std", "val_MAE",
                                 "val_MAPE", "val_R2", "train_MAPE", "best_epoch",
                                 "runs_at_max_epochs", "minutes_per_run"], f)
        row = best_mlp.loc[name]
        lines += ["", f"Chosen: learning rate = {row['lr']:g}, batch size = "
                  f"{int(row['batch_size'])}.", ""]
    lines += ["minutes_per_run: several runs were trained at the same time, so one run alone "
              "is faster."]
    (TUNE_DIR / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n" + "\n".join(lines))
    print(f"\nThis call took {(time.perf_counter() - start) / 60:.0f} minutes.")
    print("Chosen settings:", json.dumps(best))
    print("Copy them into src/config.py (RF_PARAMS and ANN_CONFIGS).")


if __name__ == "__main__":
    main()
