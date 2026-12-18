"""Train MLP-A and MLP-B (5 seeds each) and evaluate them on the validation set."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import pandas as pd

from config import (ANN_CONFIGS, ANN_SEEDS, HIST_DIR, N_WORKERS, PRED_DIR,
                    RESULTS_DIR)
from evaluate import slug
from experiment import run_parallel

METRICS = ("MAE", "RMSE", "MAPE", "R2")


def main():
    jobs = [dict(name=name, **cfg, seed=seed, keep_outputs=True)
            for name, cfg in ANN_CONFIGS.items() for seed in ANN_SEEDS]
    for name, cfg in ANN_CONFIGS.items():
        print(f"{name}: hidden {cfg['hidden']}, dropout {cfg['dropout']}, "
              f"learning rate {cfg['lr']:g}, batch size {cfg['batch_size']}")
    print(f"{len(jobs)} runs, {min(N_WORKERS, len(jobs))} at the same time\n")

    def progress(r, done, total):
        print(f"[{done:2d}/{total}] {r['name']} seed {r['seed']}: best epoch "
              f"{r['best_epoch']:3d}/{r['epochs_run']:3d} | val MAE £{r['val_MAE']:,.0f} | "
              f"MAPE {r['val_MAPE']:.2f}% | R² {r['val_R2']:.4f} | {r['train_seconds']:.0f} s",
              flush=True)

    order = list(ANN_CONFIGS)
    results = sorted(run_parallel(jobs, N_WORKERS, progress),
                     key=lambda r: (order.index(r["name"]), r["seed"]))

    HIST_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    rows, preds = [], {name: {} for name in order}
    for r in results:
        pd.DataFrame(r["history"], columns=["epoch", "train_loss", "val_loss"]).to_csv(
            HIST_DIR / f"{slug(r['name'])}_seed{r['seed']}.csv", index=False)
        preds[r["name"]][f"seed{r['seed']}"] = r["val_pred"]
        for part in ("train", "val"):
            rows.append({"model": r["name"], "seed": r["seed"], "split": part,
                         **{m: r[f"{part}_{m}"] for m in METRICS},
                         "lr": r["lr"], "batch_size": r["batch_size"],
                         "best_epoch": r["best_epoch"], "epochs_run": r["epochs_run"],
                         "n_params": r["n_params"], "train_seconds": r["train_seconds"]})
    for name, columns in preds.items():
        pd.DataFrame(columns).to_csv(PRED_DIR / f"val_{slug(name)}.csv", index=False)

    metrics = pd.DataFrame(rows)
    metrics.to_csv(RESULTS_DIR / "metrics_mlps.csv", index=False)
    summary = metrics.groupby(["model", "split"])[list(METRICS)].agg(["mean", "std"])
    print()
    print(summary.to_string(float_format=lambda v: f"{v:,.4f}"))


if __name__ == "__main__":
    main()
