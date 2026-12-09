# Reproduces every experiment in the report (CIFAR-10, ResNet-18 width 16).
# Run from the repository root:  powershell -File scripts/reproduce_report.ps1
# Runs that already have results are skipped, so you can stop (Ctrl+C) and resume.
# Total time on a laptop GPU (Quadro T1000): about 5 hours (estimate from our runs).
$ErrorActionPreference = "Stop"

# 1) Tuning: 3 candidates per method, seed 0, 5 epochs (SGD gets 2x the epochs: equal gradient budget)
py run.py tune --dataset cifar10 --epochs 5 --width 16 --small_grid --methods sgd sam bisam_log margin

# 2) Final runs: best candidate per method, seeds 1-5, 15 epochs (SGD 30)
py run.py final --dataset cifar10 --epochs 15 --width 16 --seeds 1 2 3 4 5 --methods sgd sam bisam_log margin

# 3) Equal-radius control: SAM at rho 0.02 and BiSAM at rho 0.05, seeds 1-5
foreach ($s in 1..5) {
  py train.py --method sam       --rho 0.02 --lr 0.1 --dataset cifar10 --epochs 15 --width 16 --budget grads --seed $s --tag final_cifar10_samerho --skip_existing
  py train.py --method bisam_log --rho 0.05 --lr 0.1 --dataset cifar10 --epochs 15 --width 16 --budget grads --seed $s --tag final_cifar10_samerho --skip_existing
}

# 4) Analysis
py aggregate.py --tag final_cifar10_samerho
py same_rho.py
py aggregate.py --tag final_cifar10_noise0.0 --compare bisam_log margin
py aggregate.py --tag final_cifar10_noise0.0 --direction
