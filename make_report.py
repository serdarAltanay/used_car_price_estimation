"""Tables and figures for the validation set, or for the test set with --split test."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

from config import FIG_DIR, HIST_DIR, PRED_DIR, RESULTS_DIR, RF_PARAMS
from data import load_splits
from evaluate import add_groups, error_by_group, regression_metrics, slug

MODELS = ["MLP-A", "MLP-B", "Random Forest", "Linear Regression"]
COLORS = {"MLP-A": "#257de0", "MLP-B": "#f47230",
          "Random Forest": "#00b894", "Linear Regression": "#f2a600"}
INK, INK2, GRID, AXIS, MUTED = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#9c9c9c"
BLUES = LinearSegmentedColormap.from_list(
    "blues", ["#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])

plt.rcParams.update({
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.edgecolor": AXIS, "axes.linewidth": 1.0,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0, "grid.linestyle": "-",
    "axes.axisbelow": True, "axes.titlesize": 11, "axes.titleweight": "semibold",
    "axes.titlecolor": INK, "axes.titlelocation": "left",
    "legend.frameon": False, "savefig.dpi": 200, "savefig.bbox": "tight",
})
GBP_K = FuncFormatter(lambda v, _: f"£{v / 1000:g}K" if v >= 1000 else f"£{v:g}")
INTERIM_DIR = RESULTS_DIR / "interim_week11"  # untuned results

SPLIT_NAME = {"train": "training", "val": "validation", "test": "test"}
LABEL = {"train": "Train", "val": "Val", "test": "Test"}
REFERENCE = {"val": "train", "test": "val"}
# model pairs (A, B) for the bootstrap comparison
COMPARISONS = [("MLP-B", "MLP-A"), ("MLP-B", "Random Forest"), ("MLP-A", "Random Forest")]
N_BOOT = 2000


def load_predictions(split):
    """GBP predictions per model, shape (cars, seeds)."""
    return {m: pd.read_csv(PRED_DIR / f"{split}_{slug(m)}.csv").to_numpy() for m in MODELS}


def load_metrics():
    files = ["metrics_baselines.csv", "metrics_mlps.csv", "metrics_test.csv"]
    return pd.concat([pd.read_csv(RESULTS_DIR / f) for f in files if (RESULTS_DIR / f).exists()],
                     ignore_index=True)


def fmt_pm(mean, std, digits, prefix=""):
    if pd.isna(std):
        return f"{prefix}{mean:,.{digits}f}"
    return f"{prefix}{mean:,.{digits}f} ± {std:,.{digits}f}"


def overall_table(metrics, split):
    s, r = LABEL[split], LABEL[REFERENCE[split]]
    with_net = split == "val"
    lines = [f"| Model | {s} MAE (£) | {s} RMSE (£) | {s} MAPE (%) | {s} R² | {r} MAE (£) "
             f"| {r} MAPE (%) |" + (" Weights | Best epoch |" if with_net else ""),
             "|---|" + "---:|" * (8 if with_net else 6)]
    for m in MODELS:
        d = metrics[metrics["model"] == m]
        main, ref = d[d["split"] == split], d[d["split"] == REFERENCE[split]]
        cells = [fmt_pm(main[c].mean(), main[c].std() if len(main) > 1 else np.nan, k)
                 for c, k in (("MAE", 0), ("RMSE", 0), ("MAPE", 2), ("R2", 4))]
        cells += [f"{ref['MAE'].mean():,.0f}", f"{ref['MAPE'].mean():.2f}"]
        if with_net:
            if "n_params" in d and d["n_params"].notna().any():
                cells += [f"{int(d['n_params'].dropna().iloc[0]):,}",
                          f"{main['best_epoch'].mean():.0f}"]
            else:
                cells += ["–", "–"]
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return lines


def settings_line(metrics):
    settings = []
    for m in ("MLP-A", "MLP-B"):
        d = metrics[metrics["model"] == m]
        if "lr" in d and d["lr"].notna().any():
            settings.append(f"{m}: learning rate {d['lr'].dropna().iloc[0]:g}, batch size "
                            f"{int(d['batch_size'].dropna().iloc[0])}")
    settings.append(f"Random Forest: {RF_PARAMS['n_estimators']} trees, max_features "
                    f"{RF_PARAMS['max_features']:g}, min_samples_leaf "
                    f"{RF_PARAMS['min_samples_leaf']}")
    return ["Training settings (chosen on the validation set by `tune.py`): "
            + "; ".join(settings) + ".", ""]


def tuning_effect_table(metrics):
    """Validation MAE and MAPE before and after tuning."""
    if not (INTERIM_DIR / "metrics_mlps.csv").exists():
        return []
    before = pd.concat([pd.read_csv(INTERIM_DIR / f"metrics_{part}.csv")
                        for part in ("baselines", "mlps")], ignore_index=True)
    lines = ["## Effect of tuning", "",
             "Before = the untuned settings of the Week 11 progress report "
             "(`results/interim_week11/`): learning rate 0.001 and batch size 256 for both "
             "MLPs, max_features 1.0 for the Random Forest (one run then, 5 seeds now). "
             "MLP-A kept its settings: its small change only comes from a different batch "
             "order (the MLPs were trained on the GPU then and on the CPU now), so it shows "
             "how much a re-run alone changes the numbers.", "",
             "| Model | Val MAE before (£) | Val MAE now (£) | Val MAPE before (%) "
             "| Val MAPE now (%) |", "|---|---:|---:|---:|---:|"]
    for m in ("MLP-A", "MLP-B", "Random Forest"):
        cells = []
        for col, digits in (("MAE", 0), ("MAPE", 2)):
            for d in (before, metrics):
                v = d.loc[(d["model"] == m) & (d["split"] == "val"), col]
                cells.append(fmt_pm(v.mean(), v.std() if len(v) > 1 else np.nan, digits))
        lines.append(f"| {m} | " + " | ".join(cells) + " |")
    return lines + [""]


def comparison_table(df, preds, split):
    """Paired bootstrap of the MAE and MAPE differences between two models."""
    y = df["price"].to_numpy(dtype=float)
    abs_err = {m: np.abs(y[:, None] - preds[m]).mean(axis=1) for m in MODELS}  # mean of seeds
    lines = [f"## Model comparisons ({SPLIT_NAME[split]} set)", "",
             "Difference A − B of the mean error: negative = model A has the smaller error. "
             "Each car's error is first averaged over the seeds of a model. The 95% interval "
             f"comes from {N_BOOT:,} bootstrap samples of the cars (both models are judged on "
             "the same resampled cars). It shows how much the difference could change with "
             "another sample of cars; if it does not contain 0, the difference is clear.", "",
             "| A − B | MAE difference (£) | 95% interval (£) | MAPE difference (points) "
             "| 95% interval (points) |", "|---|---:|---:|---:|---:|"]
    for a, b in COMPARISONS:
        d_abs = abs_err[a] - abs_err[b]
        d_pct = 100 * d_abs / y
        rng = np.random.default_rng(0)  # same resamples for every pair
        boot = np.empty((N_BOOT, 2))
        for i in range(N_BOOT):
            idx = rng.integers(0, len(y), len(y))
            boot[i] = d_abs[idx].mean(), d_pct[idx].mean()
        lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
        lines.append(f"| {a} − {b} | {d_abs.mean():+,.0f} | {lo[0]:+,.0f} to {hi[0]:+,.0f} "
                     f"| {d_pct.mean():+.2f} | {lo[1]:+.2f} to {hi[1]:+.2f} |")
    return lines + [""]


def group_errors(df, preds, group_col):
    """MAE and MAPE per group (mean over seeds)."""
    out = {}
    for m in MODELS:
        per_seed = [error_by_group(df, preds[m][:, s], group_col)
                    for s in range(preds[m].shape[1])]
        out[m] = sum(per_seed) / len(per_seed)
    return out


def group_table(errors, title, metric="MAPE"):
    first = errors[MODELS[0]]
    unit = "%" if metric == "MAPE" else "£"
    lines = [f"### {title} ({metric}, {unit})", "",
             "| Group | Cars | " + " | ".join(MODELS) + " |",
             "|---|---:|" + "---:|" * len(MODELS)]
    for g in first.index:
        vals = [f"{errors[m].loc[g, metric]:,.{2 if metric == 'MAPE' else 0}f}" for m in MODELS]
        lines.append(f"| {g} | {int(first.loc[g, 'n']):,} | " + " | ".join(vals) + " |")
    return lines + [""]


def hardest_models(df, pred_seeds, min_cars=20, top=10):
    """Car models with the highest MAPE (mean over seeds)."""
    tmp = df[["brand", "model", "price"]].copy()
    price = tmp["price"].to_numpy(dtype=float)[:, None]
    tmp["ape"] = (100 * np.abs(price - pred_seeds) / price).mean(axis=1)
    g = tmp.groupby(["brand", "model"])
    table = pd.DataFrame({"cars": g.size(), "median_price": g["price"].median(),
                          "MAPE": g["ape"].mean()})
    return table[table["cars"] >= min_cars].sort_values("MAPE", ascending=False).head(top)


def fig_loss_curves(seed=0):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, m in zip(axes, ["MLP-A", "MLP-B"]):
        h = pd.read_csv(HIST_DIR / f"{slug(m)}_seed{seed}.csv")
        best = int(h.loc[h["val_loss"].idxmin(), "epoch"])
        ax.plot(h["epoch"], h["train_loss"], color=MUTED, lw=2, solid_capstyle="round",
                label="Training loss")
        ax.plot(h["epoch"], h["val_loss"], color=COLORS[m], lw=2, solid_capstyle="round",
                label="Validation loss")
        ax.axvline(best, color=INK2, lw=1.5, ls=(0, (6, 4)))
        ax.text(best, 0.97, f" best epoch {best}", transform=ax.get_xaxis_transform(),
                color=INK2, fontsize=9, va="top", ha="left")
        ax.set_title(m)
        ax.set_xlabel("Epoch")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(FixedLocator([0.008, 0.01, 0.015, 0.02, 0.03, 0.05]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.legend(loc="upper center", fontsize=9, bbox_to_anchor=(0.4, 0.9))
    axes[0].set_ylabel("MSE of log(price), log scale")
    fig.suptitle(f"Loss curves (seed {seed}). Training stops 20 epochs after the best "
                 "validation loss. The training loss is measured with dropout on,\n"
                 "so for MLP-B it lies above the validation loss.",
                 x=0.06, ha="left", color=INK2, fontsize=10, y=1.06)
    fig.savefig(FIG_DIR / "loss_curves.png")
    plt.close(fig)


def fig_pred_vs_actual(df, preds, split, file_name):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8.4), sharex=True, sharey=True)
    y = df["price"].to_numpy(dtype=float)
    lo, hi = 400, 200_000
    for ax, m in zip(axes.ravel(), MODELS):
        p = preds[m][:, 0]
        mape = regression_metrics(y, p)["MAPE"]
        hb = ax.hexbin(y, p, gridsize=55, xscale="log", yscale="log", bins="log",
                       mincnt=1, cmap=BLUES, linewidths=0, extent=(np.log10(lo), np.log10(hi),
                                                                     np.log10(lo), np.log10(hi)))
        ax.plot([lo, hi], [lo, hi], color=INK2, lw=1.5, ls=(0, (6, 4)))
        ax.text(hi * 0.4, hi * 0.95, "perfect prediction ", color=INK2, fontsize=8.5,
                ha="right", va="top")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_title(f"{m}   (MAPE {mape:.1f}%)")
        ax.xaxis.set_major_formatter(GBP_K)
        ax.yaxis.set_major_formatter(GBP_K)
        ax.grid(True, which="major")
    for ax in axes[1]:
        ax.set_xlabel("Actual price (log scale)")
    for ax in axes[:, 0]:
        ax.set_ylabel("Predicted price (log scale)")
    cbar = fig.colorbar(hb, ax=axes, shrink=0.6, pad=0.02)
    cbar.set_label("Cars per hexagon (log scale)", color=INK2)
    cbar.outline.set_visible(False)
    fig.suptitle(f"Predicted vs actual price, {SPLIT_NAME[split]} set ({len(df):,} cars; "
                 "MLPs and Random Forest: seed 0)", x=0.06, ha="left", color=INK2,
                 fontsize=10, y=0.94)
    fig.savefig(FIG_DIR / file_name)
    plt.close(fig)


def fig_group_bars(errors, file_name, title, xlabel):
    groups = list(errors[MODELS[0]].index)
    counts = errors[MODELS[0]]["n"].astype(int)
    width = 0.19
    fig, ax = plt.subplots(figsize=(max(6.5, 1.05 * len(groups) + 1.5), 4))
    x = np.arange(len(groups))
    for i, m in enumerate(MODELS):
        offset = (i - (len(MODELS) - 1) / 2) * (width + 0.015)
        ax.bar(x + offset, errors[m]["MAPE"].to_numpy(), width=width, color=COLORS[m],
               label=m, linewidth=0)
    ax.set_xticks(x, [f"{g}\nn={counts[g]:,}" for g in groups], fontsize=9)
    ax.set_ylabel("MAPE (%)")
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", visible=False)
    ax.set_title(title, pad=30)
    ax.legend(ncols=4, loc="lower left", bbox_to_anchor=(0, 1.0), fontsize=9,
              handlelength=1.0, columnspacing=1.2, borderaxespad=0.3)
    fig.savefig(FIG_DIR / file_name)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Tables and figures for the results.")
    parser.add_argument("--split", choices=("val", "test"), default="val",
                        help="val (default) or test (only after evaluate_test.py)")
    split = parser.parse_args().split
    sys.stdout.reconfigure(errors="replace")
    name, prefix = SPLIT_NAME[split], ("" if split == "val" else "test_")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    _train, val, test = load_splits()
    df = add_groups(val if split == "val" else test)
    preds = load_predictions(split)
    metrics = load_metrics()

    by_brand = group_errors(df, preds, "brand")
    by_age = group_errors(df, preds, "age_group")
    by_price = group_errors(df, preds, "price_range")

    if split == "val":
        lines = ["# Validation results (tuned settings)", "",
                 "Generated by `make_report.py`. All numbers are on the **validation** set "
                 f"({len(df):,} cars), which was used for early stopping and to choose the "
                 "settings."]
    else:
        lines = ["# Test results (final evaluation)", "",
                 "Generated by `make_report.py --split test` from the output of "
                 f"`evaluate_test.py`. All numbers are on the **test** set ({len(df):,} cars), "
                 "which was used once, after every setting had been chosen on the "
                 "validation set."]
    lines += ["Models learn log(price); predictions are converted to GBP with exp() before "
              "the metrics. MLP and Random Forest rows: mean ± standard deviation over 5 "
              "seeds.", "", "## Overall", ""] + overall_table(metrics, split) + [""]
    lines += settings_line(metrics)
    if split == "val":
        lines += tuning_effect_table(metrics)
    lines += comparison_table(df, preds, split)
    lines += ["## Errors by group", "",
              "MLP and Random Forest values are averaged over the 5 seeds.", ""]
    lines += group_table(by_brand, "By brand")
    lines += group_table(by_age, "By car age in years")
    lines += group_table(by_price, "By actual price range (GBP)")
    lines += group_table(by_price, "By actual price range (GBP)", metric="MAE")

    hard = hardest_models(df, preds["MLP-B"])
    lines += ["## Car models with the highest error (MLP-B, MAPE averaged over 5 seeds, "
              f"car models with at least 20 cars in the {name} set)", "",
              "| Brand | Model | Cars | Median price (£) | MAPE (%) |",
              "|---|---|---:|---:|---:|"]
    for (brand, model), r in hard.iterrows():
        lines.append(f"| {brand} | {model} | {int(r['cars'])} | {r['median_price']:,.0f} "
                     f"| {r['MAPE']:.2f} |")
    (RESULTS_DIR / f"summary_{split}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    if split == "val":
        fig_loss_curves()
    fig_pred_vs_actual(df, preds, split, f"{prefix}pred_vs_actual.png")
    title = name.capitalize()
    fig_group_bars(by_brand, f"{prefix}mape_by_brand.png", f"{title} MAPE by brand", "Brand")
    fig_group_bars(by_age, f"{prefix}mape_by_age.png", f"{title} MAPE by car age",
                   "Car age (years)")
    fig_group_bars(by_price, f"{prefix}mape_by_price.png",
                   f"{title} MAPE by actual price range", "Actual price range (GBP)")
    print(f"\nFigures saved in {FIG_DIR}")


if __name__ == "__main__":
    main()
