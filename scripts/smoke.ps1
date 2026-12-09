# Pipeline check on tiny random data (no download, CPU is fine): every method, 1 epoch, 2 seeds.
# Run from the repository root:  powershell -File scripts/smoke.ps1
$ErrorActionPreference = "Stop"
foreach ($s in 1..2) {
  foreach ($m in "sgd","sam","asam","bisam_log","bisam_tanh","margin","random") {
    py train.py --method $m --rho 0.05 --epochs 1 --width 8 --seed $s --fake_data --num_workers 0 --tag smoke --out results_smoke
  }
}
py aggregate.py --tag smoke --root results_smoke
