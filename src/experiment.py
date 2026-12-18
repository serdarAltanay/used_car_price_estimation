"""One MLP training run, and several runs in parallel (one CPU thread per run)."""
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import torch

from config import MAX_EPOCHS, PATIENCE
from data import load_splits, make_matrices
from evaluate import regression_metrics, to_gbp
from models import build_mlp, count_params, predict, train_mlp

_DATA = {}  # data of the worker process


def _init_worker(with_test=False):
    """Load and preprocess the data once per worker (test part only if with_test)."""
    torch.set_num_threads(1)
    train, val, test = load_splits()
    parts = {"train": train, "val": val}
    if with_test:
        parts["test"] = test
    _pre, xs, ys = make_matrices(*parts.values())
    # standardize the target with training statistics
    y_mean, y_std = float(ys[0].mean()), float(ys[0].std())
    for (part, df), X, y in zip(parts.items(), xs, ys):
        _DATA[part], _DATA[f"X_{part}"], _DATA[f"z_{part}"] = df, X, (y - y_mean) / y_std
    _DATA.update(parts=list(parts), y_mean=y_mean, y_std=y_std)


def run_mlp(job):
    """Train one MLP and compute its metrics on every loaded part.

    job: name, hidden, dropout, lr, batch_size, seed (keep_outputs: also return the loss
    history and the predictions).
    """
    d, device = _DATA, torch.device("cpu")
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    model = build_mlp(d["X_train"].shape[1], job["hidden"], job["dropout"])

    start = time.perf_counter()
    model, history, best_epoch = train_mlp(
        model, d["X_train"], d["z_train"], d["X_val"], d["z_val"], seed=job["seed"],
        lr=job["lr"], batch_size=job["batch_size"],
        max_epochs=job.get("max_epochs", MAX_EPOCHS), patience=PATIENCE, device=device)
    seconds = time.perf_counter() - start

    scale = d["y_std"] ** 2  # loss back on the log(price) scale
    result = {key: job[key] for key in ("name", "lr", "batch_size", "seed")}
    result.update(val_loss=min(h[2] for h in history) * scale, best_epoch=best_epoch,
                  epochs_run=len(history), n_params=count_params(model),
                  train_seconds=round(seconds, 1))
    for part in d["parts"]:
        pred_gbp = to_gbp(predict(model, d[f"X_{part}"], device) * d["y_std"] + d["y_mean"])
        for metric, value in regression_metrics(d[part]["price"], pred_gbp).items():
            result[f"{part}_{metric}"] = value
        if part != "train" and job.get("keep_outputs"):
            result[f"{part}_pred"] = pred_gbp
    if job.get("keep_outputs"):
        result["history"] = [(e, tr * scale, va * scale) for e, tr, va in history]
    return result


def run_parallel(jobs, workers, on_result=None, with_test=False):
    """Run the jobs in `workers` processes and return the results."""
    results = []
    with ProcessPoolExecutor(max_workers=min(workers, len(jobs)), initializer=_init_worker,
                             initargs=(with_test,)) as pool:
        futures = [pool.submit(run_mlp, job) for job in jobs]
        for future in as_completed(futures):
            results.append(future.result())
            if on_result:
                on_result(results[-1], len(results), len(jobs))
    return results
