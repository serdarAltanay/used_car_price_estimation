"""Final evaluation on the test set. Run once, after all settings are fixed.

The models are trained again with the same settings and seeds; their validation metrics
are checked against the saved ones before the test set is predicted.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

from config import ANN_CONFIGS, ANN_SEEDS, N_WORKERS, PRED_DIR, RESULTS_DIR
from data import load_splits, make_matrices
from evaluate import regression_metrics, slug, to_gbp
from experiment import run_parallel
from models import BASELINE_RUNS, make_baseline

METRICS = ["MAE", "RMSE", "MAPE", "R2"]
ORDER = ["MLP-A", "MLP-B", "Random Forest", "Linear Regression"]


def pred_column(seed):
    return "pred_price" if seed is None else f"seed{seed}"


def run_baselines(train, val, test):
    """Baselines as in train_baselines.py, with test predictions."""
    _pre, (X_train, X_val, X_test), (y_train, _, _) = make_matrices(train, val, test)
    rows, preds = [], {}
    for name, seed in BASELINE_RUNS:
        start = time.perf_counter()
        model = make_baseline(name, seed).fit(X_train, y_train)
        for part, X, df in (("val", X_val, val), ("test", X_test, test)):
            pred = to_gbp(model.predict(X))
            rows.append({"model": name, "seed": seed, "split": part,
                         **regression_metrics(df["price"], pred)})
            if part == "test":
                preds.setdefault(name, {})[pred_column(seed)] = pred
        del model  # a forest needs about 2 GB of memory
        label = name if seed is None else f"{name} seed {seed}"
        print(f"{label:22s} done in {time.perf_counter() - start:5.1f} s", flush=True)
    return rows, preds


def run_mlps():
    """MLPs as in train_mlps.py, with test predictions."""
    jobs = [dict(name=name, **cfg, seed=seed, keep_outputs=True)
            for name, cfg in ANN_CONFIGS.items() for seed in ANN_SEEDS]

    def progress(r, done, total):
        print(f"[{done:2d}/{total}] {r['name']} seed {r['seed']} done "
              f"(best epoch {r['best_epoch']})", flush=True)

    results = sorted(run_parallel(jobs, N_WORKERS, progress, with_test=True),
                     key=lambda r: (ORDER.index(r["name"]), r["seed"]))
    rows, preds = [], {}
    for r in results:
        for part in ("val", "test"):
            rows.append({"model": r["name"], "seed": r["seed"], "split": part,
                         **{m: r[f"{part}_{m}"] for m in METRICS}})
        preds.setdefault(r["name"], {})[f"seed{r['seed']}"] = r["test_pred"]
    return rows, preds


def check_same_models(now):
    """Check that the validation metrics match the saved ones (same models)."""
    saved = pd.concat([pd.read_csv(RESULTS_DIR / f"metrics_{part}.csv")
                       for part in ("baselines", "mlps")], ignore_index=True)
    same_seed = lambda d: d.assign(seed=d["seed"].astype(float).fillna(-1))
    saved = same_seed(saved[saved["split"] == "val"])
    now = same_seed(now[now["split"] == "val"])
    both = now.merge(saved, on=["model", "seed"], suffixes=("", "_saved"))
    worst = max(((both[m] - both[f"{m}_saved"]) / both[f"{m}_saved"]).abs().max()
                for m in METRICS)
    if len(both) == len(now) == len(saved) and worst < 1e-9:
        print(f"Check passed: the validation metrics of all {len(both)} runs match the saved "
              f"ones (largest relative difference {worst:.0e}), so the test predictions come "
              "from the same models.")
    else:
        print(f"WARNING: the runs do not match the saved validation results "
              f"({len(both)} of {len(now)} runs matched, largest relative difference "
              f"{worst:.0e}). Run train_baselines.py and train_mlps.py again first.")


def main():
    start = time.perf_counter()
    train, val, test = load_splits()
    print(f"Test part: {len(test):,} cars, used here for the first time.\n")

    rows, preds = run_baselines(train, val, test)
    print(f"\nMLPs ({min(N_WORKERS, 2 * len(ANN_SEEDS))} runs at the same time)")
    mlp_rows, mlp_preds = run_mlps()
    rows += mlp_rows
    preds.update(mlp_preds)

    metrics = pd.DataFrame(rows)
    metrics["seed"] = metrics["seed"].astype("Int64")  # empty for Linear Regression
    metrics["order"] = metrics["model"].map(ORDER.index)
    metrics = metrics.sort_values(["order", "seed", "split"]).drop(columns="order")
    print()
    check_same_models(metrics)

    test_metrics = metrics[metrics["split"] == "test"]
    test_metrics.to_csv(RESULTS_DIR / "metrics_test.csv", index=False)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    for name, columns in preds.items():
        pd.DataFrame(columns).to_csv(PRED_DIR / f"test_{slug(name)}.csv", index=False)

    summary = test_metrics.groupby("model", sort=False)[METRICS].agg(["mean", "std"])
    print("\nTest results (mean and standard deviation over the seeds):")
    print(summary.to_string(float_format=lambda v: f"{v:,.4f}"))
    print(f"\nDone in {(time.perf_counter() - start) / 60:.1f} minutes. "
          "Next: py -3.14 make_report.py --split test")


if __name__ == "__main__":
    main()
