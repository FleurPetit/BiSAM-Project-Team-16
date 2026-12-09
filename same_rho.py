"""Same-radius comparison BiSAM(-log) vs SAM, combining the main tag and the control tag.

  rho 0.02: SAM from the control tag,  BiSAM from the main tag
  rho 0.05: SAM from the main tag,     BiSAM from the control tag

  py same_rho.py                      # defaults match the commands in this project
Welch and paired tests per radius, plus a pooled test: the per-seed difference averaged over the two
radii, tested against 0 (exploratory; seed pairing across tags is nominal).
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import ttest_1samp, ttest_ind, ttest_rel

from aggregate import load


def pick(df, method, rho):
    return df[(df.method == method) & np.isclose(df.rho, rho)].set_index("seed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--main", default="final_cifar10_noise0.0")
    ap.add_argument("--control", default="final_cifar10_samerho")
    ap.add_argument("--rhos", nargs="+", type=float, default=[0.02, 0.05])
    a = ap.parse_args()
    df = pd.concat([load(a.main), load(a.control)], ignore_index=True)
    base = ["test_acc", "test_ece", "test_loss", "gap", "hess_eig", "sharp_005", "time"]
    metrics = [m for m in base + sorted(c for c in df.columns if c.startswith("flip_")) if m in df.columns]
    diffs = {m: [] for m in metrics}
    for rho in a.rhos:
        s, b = pick(df, "sam", rho), pick(df, "bisam_log", rho)
        common = s.index.intersection(b.index)
        print(f"\nrho = {rho}: BiSAM - SAM   (n = {len(common)} seeds)")
        for m in metrics:
            x, y = s.loc[common, m].astype(float), b.loc[common, m].astype(float)
            d = y - x
            diffs[m].append(d)
            p_w = ttest_ind(y, x, equal_var=False).pvalue
            p_r = ttest_rel(y, x).pvalue
            print(f"  {m:14s} SAM={x.mean():.4f}  BiSAM={y.mean():.4f}  diff={d.mean():+.4f}  "
                  f"p_welch={p_w:.3f}  p_paired={p_r:.3f}")
    print("\nPooled over radii (per-seed mean difference, one-sample t-test vs 0):")
    for m in metrics:
        d = pd.concat(diffs[m], axis=1).mean(axis=1).dropna()
        print(f"  {m:14s} diff={d.mean():+.4f}  sd={d.std(ddof=1):.4f}  p={ttest_1samp(d, 0.0).pvalue:.3f}  n={len(d)}")


if __name__ == "__main__":
    main()
