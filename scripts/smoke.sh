#!/usr/bin/env bash
# Pipeline check on tiny random data (no download, CPU ok). Every method, 1 epoch, 2 seeds.
set -e
for s in 1 2; do
  for m in sgd sam asam bisam_log bisam_tanh margin random; do
    python train.py --method $m --rho 0.05 --epochs 1 --width 8 --seed $s --fake_data --num_workers 0 \
      --tag smoke --out results_smoke
  done
done
python aggregate.py --tag smoke --root results_smoke
python aggregate.py --tag smoke --root results_smoke --compare sam bisam_log
