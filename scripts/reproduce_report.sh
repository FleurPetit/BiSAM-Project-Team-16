#!/usr/bin/env bash
# Reproduces every experiment in the report (CIFAR-10, ResNet-18 width 16). Run from the repository root.
# Runs that already have results are skipped, so you can stop (Ctrl+C) and resume.
set -e

# 1) Tuning: 3 candidates per method, seed 0, 5 epochs (SGD gets 2x the epochs: equal gradient budget)
python run.py tune --dataset cifar10 --epochs 5 --width 16 --small_grid --methods sgd sam bisam_log margin

# 2) Final runs: best candidate per method, seeds 1-5, 15 epochs (SGD 30)
python run.py final --dataset cifar10 --epochs 15 --width 16 --seeds 1 2 3 4 5 --methods sgd sam bisam_log margin

# 3) Equal-radius control: SAM at rho 0.02 and BiSAM at rho 0.05, seeds 1-5
for s in 1 2 3 4 5; do
  python train.py --method sam       --rho 0.02 --lr 0.1 --dataset cifar10 --epochs 15 --width 16 --budget grads --seed $s --tag final_cifar10_samerho --skip_existing
  python train.py --method bisam_log --rho 0.05 --lr 0.1 --dataset cifar10 --epochs 15 --width 16 --budget grads --seed $s --tag final_cifar10_samerho --skip_existing
done

# 4) Analysis
python aggregate.py --tag final_cifar10_samerho
python same_rho.py
python aggregate.py --tag final_cifar10_noise0.0 --compare bisam_log margin
python aggregate.py --tag final_cifar10_noise0.0 --direction
