"""Windows-friendly runner (replaces scripts/*.sh). Finished runs are skipped, so you can stop (Ctrl+C) and resume.

  py run.py tune  --dataset cifar10 --epochs 15 --width 16 --methods sgd sam bisam_log margin
  py run.py final --dataset cifar10 --epochs 15 --width 16 --methods sgd sam bisam_log margin --seeds 1 2 3
  py run.py final ... --noise 0.2          # label-noise experiment (reuses the tuned hyperparameters)

`final` picks, for each method, the tuning run with the best VALIDATION accuracy. Use the same
--dataset/--width in `tune` and `final` (--epochs may be shorter for tuning; say so in the report).
"""
import argparse
import os
import subprocess
import sys

from aggregate import load

GRIDS = {"sgd": ("lr", [0.025, 0.05, 0.1, 0.2]),
         "random": ("rho", [0.05, 0.2, 1.0, 5.0]),
         "asam": ("rho", [0.25, 0.5, 1.0, 2.0])}
DEFAULT_GRID = ("rho", [0.02, 0.05, 0.1, 0.2])
GRIDS_SMALL = {"sgd": ("lr", [0.05, 0.1, 0.2]),
               "random": ("rho", [0.05, 0.2, 1.0]),
               "asam": ("rho", [0.5, 1.0, 2.0])}
DEFAULT_SMALL = ("rho", [0.02, 0.05, 0.1])


def train(args):
    cmd = [sys.executable, "train.py", "--skip_existing"] + [str(x) for x in args]
    if subprocess.run(cmd).returncode != 0:
        print("!! run failed:", " ".join(cmd), flush=True)


def best_configs(tag):
    df = load(tag)
    if df.empty:
        raise SystemExit(f"no tuning results in results/{tag}; run `py run.py tune ...` first")
    best = df.loc[df.groupby("method")["val_acc"].idxmax()]
    print("Best config per method (validation accuracy):")
    print(best[["method", "rho", "lr", "val_acc", "epochs"]].to_string(index=False), flush=True)
    return best


def tune(a):
    tag = f"tune_{a.dataset}"
    common = ["--dataset", a.dataset, "--epochs", a.epochs, "--width", a.width, "--seed", 0,
              "--budget", "grads", "--tag", tag, "--no_hessian", "--num_workers", a.num_workers]
    grids, default = (GRIDS_SMALL, DEFAULT_SMALL) if a.small_grid else (GRIDS, DEFAULT_GRID)
    for m in a.methods:
        key, vals = grids.get(m, default)
        for v in vals:
            extra = ["--method", m, "--lr", v] if key == "lr" else ["--method", m, "--rho", v, "--lr", 0.1]
            train(extra + common)
    best_configs(tag)


def final(a):
    best = best_configs(f"tune_{a.dataset}")
    methods = a.methods or list(best.method)
    tag = f"final_{a.dataset}_noise{a.noise}"
    for s in a.seeds:  # seeds outermost: if you stop early, every method has the same seeds
        for m in methods:
            row = best[best.method == m].iloc[0]
            args = ["--method", m, "--lr", row.lr] + ([] if m == "sgd" else ["--rho", row.rho])
            train(args + ["--dataset", a.dataset, "--epochs", a.epochs, "--width", a.width,
                          "--budget", "grads", "--label_noise", a.noise, "--seed", s, "--tag", tag,
                          "--num_workers", a.num_workers])
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    subprocess.run([sys.executable, "aggregate.py", "--tag", tag], env=env)
    for base, other in [("sam", "bisam_log"), ("sam", "margin"), ("sgd", "sam")]:
        if base in methods and other in methods:
            out = subprocess.run([sys.executable, "aggregate.py", "--tag", tag, "--compare", base, other],
                                 capture_output=True, text=True, encoding="utf-8", env=env).stdout
            print(out)
            with open(os.path.join("results", tag, f"compare_{base}_vs_{other}.txt"), "w", encoding="utf-8") as f:
                f.write(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=["tune", "final"])
    p.add_argument("--dataset", default="cifar10")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--width", type=int, default=32)
    p.add_argument("--methods", nargs="+", default=["sgd", "sam", "bisam_log", "margin", "random"])
    p.add_argument("--seeds", nargs="+", type=int, default=[1, 2, 3, 4, 5])
    p.add_argument("--noise", type=float, default=0.0)
    p.add_argument("--small_grid", action="store_true", help="3 tuning trials per method instead of 4")
    p.add_argument("--num_workers", type=int, default=4)
    a = p.parse_args()
    (tune if a.stage == "tune" else final)(a)
