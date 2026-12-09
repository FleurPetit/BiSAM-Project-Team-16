"""Aggregate results over seeds, pick best tuning configs, run paired tests, and test the flat-minima hypothesis.

  python aggregate.py --tag tune_cifar10 --select                       # best config per method (VALIDATION acc)
  python aggregate.py --tag final_cifar10_noise0.0                      # mean +- std table, CSV, scatter plots
  python aggregate.py --tag final_cifar10_noise0.0 --compare sam bisam_log   # paired + Welch tests
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd


def load(tag, root="results"):
    rows = []
    for f in sorted(glob.glob(os.path.join(root, tag, "*", "results.json"))):
        r = json.load(open(f))
        a = r["args"]
        row = dict(
            dataset=a["dataset"], method=a["method"], rho=a["rho"] if a["method"] != "sgd" else 0.0,
            lr=a["lr"], noise=a["label_noise"], budget=a["budget"], seed=a["seed"],
            epochs=r["epochs_run"], time=r["train_time"],
            train_loss=r["train_eval"]["loss"], train_acc=r["train_eval"]["acc"],
            val_acc=r["val"]["acc"], test_acc=r["test"]["acc"], test_loss=r["test"]["loss"],
            test_ece=r["test"]["ece"], gap=r["test"]["loss"] - r["train_eval"]["loss"],
            sharp_005=r.get("sharp_0.05"), sharp_01=r.get("sharp_0.1"),
            sharp_asam=r.get("sharp_asam_1.0"), hess_eig=r.get("hess_eig"), hess_trace=r.get("hess_trace"),
        )
        for k, v in r.get("flip", {}).items():
            row[f"flip_{k}"] = v
        rows.append(row)
    return pd.DataFrame(rows)


def mean_std(df, keys, cols):
    g = df.groupby(keys)
    out = g[cols].mean().round(4).astype(str) + " ± " + g[cols].std().fillna(0).round(4).astype(str)
    out["n_seeds"] = g.size()
    return out


def compare(df, m1, m2, metrics):
    """Paired (matched seeds) and Welch tests of m2 - m1. Requires one config per method in `df`."""
    from scipy.stats import ttest_ind, ttest_rel
    a = df[df.method == m1].set_index("seed")
    b = df[df.method == m2].set_index("seed")
    if a.index.duplicated().any() or b.index.duplicated().any():
        print("WARNING: several configs per method in this tag; filter to one config first.")
    common = a.index.intersection(b.index)
    print(f"\n{m2} - {m1}  (n = {len(common)} matched seeds)")
    for met in metrics:
        x, y = a.loc[common, met].dropna(), b.loc[common, met].dropna()
        if len(x) < 2 or len(y) < 2:
            continue
        d = (b.loc[common, met] - a.loc[common, met]).dropna()
        p_rel = ttest_rel(y, x).pvalue if len(d) >= 2 else float("nan")
        p_w = ttest_ind(y, x, equal_var=False).pvalue
        sd = d.std(ddof=1)
        eff = d.mean() / sd if sd > 0 else float("nan")
        print(f"  {met:14s} {m1}={x.mean():.4f}  {m2}={y.mean():.4f}  diff={d.mean():+.4f}  "
              f"p_paired={p_rel:.3f}  p_welch={p_w:.3f}  d_z={eff:+.2f}")


def direction_test(df):
    """Within-model test of perturbation strength: for the SAME trained model and radius, does the
    BiSAM / margin direction flip more correctly classified samples than the cross-entropy direction?"""
    from scipy.stats import ttest_1samp
    print("\nFlip-rate difference vs the CE direction, same model (mean over seeds, one-sample t-test vs 0)")
    for m, sub in df.groupby("method"):
        for rho in ("0.05", "0.1"):
            for nm in ("bisam", "margin"):
                a, b = f"flip_{nm}_{rho}", f"flip_ce_{rho}"
                if a not in sub or b not in sub:
                    continue
                d = (sub[a] - sub[b]).dropna()
                if len(d) < 2:
                    continue
                p_val = ttest_1samp(d, 0.0).pvalue if d.std(ddof=1) > 0 else float("nan")
                print(f"  model={m:10s} rho={rho:4s} {nm:6s}-ce  diff={d.mean():+.4f}  sd={d.std(ddof=1):.4f}  p={p_val:.3f}  n={len(d)}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", required=True)
    p.add_argument("--root", default="results")
    p.add_argument("--select", action="store_true")
    p.add_argument("--compare", nargs=2, metavar=("BASE", "OTHER"))
    p.add_argument("--direction", action="store_true", help="within-model flip-rate comparison of ascent directions")
    a = p.parse_args()
    df = load(a.tag, a.root)
    if df.empty:
        raise SystemExit("no results found")
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)

    if a.select:
        best = df.loc[df.groupby("method")["val_acc"].idxmax(), ["method", "rho", "lr", "val_acc", "epochs"]]
        print("Best config per method (by validation accuracy):\n", best.to_string(index=False))
        return

    if a.direction:
        direction_test(df)
        return

    flip_cols = sorted(c for c in df.columns if c.startswith("flip_"))
    metrics = ["test_acc", "test_ece", "test_loss", "gap", "hess_eig", "sharp_005", "time"] + flip_cols
    if a.compare:
        compare(df, a.compare[0], a.compare[1], [m for m in metrics if m in df.columns])
        return

    keys = ["dataset", "method", "rho", "lr", "noise", "budget"]
    cols = ["test_acc", "test_ece", "test_loss", "train_loss", "gap", "hess_eig", "hess_trace",
            "sharp_005", "sharp_01", "sharp_asam", "time"] + flip_cols
    cols = [c for c in cols if c in df.columns]
    table = mean_std(df, keys, cols)
    print(table.to_string())
    out_dir = os.path.join(a.root, a.tag)
    table.to_csv(os.path.join(out_dir, "summary.csv"))
    df.to_csv(os.path.join(out_dir, "all_runs.csv"), index=False)

    # ---- does sharpness / perturbation strength predict generalization? (confounded by method: see README) ----
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.stats import spearmanr

    panels = [("hess_eig", "test_acc", "top Hessian eigenvalue", "test acc"),
              ("sharp_005", "gap", "eps-sharpness (rho=0.05)", "test loss - train loss"),
              ("flip_ce_0.05", "test_acc", "flip rate, CE ascent (rho=0.05)", "test acc"),
              ("hess_eig", "test_ece", "top Hessian eigenvalue", "test ECE")]
    panels = [q for q in panels if q[0] in df.columns and q[1] in df.columns]
    d = df.dropna(subset=[q[0] for q in panels])
    if len(d) >= 4 and panels:
        fig, axes = plt.subplots(2, 2, figsize=(11, 8))
        for ax, (x, y, xl, yl) in zip(axes.ravel(), panels):
            for m, sub in d.groupby("method"):
                ax.scatter(sub[x], sub[y], label=m)
            rho_s, pv = spearmanr(d[x], d[y])
            ax.set_title(f"Spearman = {rho_s:.2f} (p={pv:.2f}), all runs")
            ax.set_xlabel(xl)
            ax.set_ylabel(yl)
        axes[0, 0].legend(fontsize=7)
        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "flatness_vs_generalization.png"), dpi=150)
        print("saved flatness_vs_generalization.png")


if __name__ == "__main__":
    main()
