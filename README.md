# Does a stronger perturbation make SAM better? A controlled look at BiSAM

Course project (optimization for AI). We re-evaluate **BiSAM** (Xie et al., ICML 2024, [arXiv:2407.12993](https://arxiv.org/abs/2407.12993))
against SAM and SGD on CIFAR-10 with a small ResNet-18, under an **equal gradient budget**, **equal tuning effort**,
5 seeds and a margin-loss control, and we test whether the proposed explanation (a stronger perturbation that finds
flatter minima) holds up.

BiSAM changes one thing in SAM: the loss used to pick the perturbation. SAM raises cross-entropy; BiSAM raises a lower
bound of the 0-1 error. The weight update still uses cross-entropy.

## Research questions
1. Does BiSAM beat SAM at equal compute, equal tuning and several seeds, and does the gap survive at the same radius ρ?
2. Is BiSAM's perturbation stronger, and does it lead to flatter minima?
3. Do flatter minima go together with better accuracy and calibration?
4. Does a plain margin ascent loss do as well as BiSAM?
5. Do the conclusions hold under label noise and in wall-clock time? (Label noise is implemented, `--label_noise`, but was not run for the report.)

## Repository layout
```
.
├── train.py            train and evaluate one model (all methods, all metrics)
├── run.py              runs the tuning and final stages (finished runs are skipped, so you can resume)
├── aggregate.py        mean ± std tables, paired/Welch tests (--compare), direction test (--direction), plots
├── same_rho.py         equal-radius comparison of BiSAM and SAM across two result folders
├── src/
│   ├── optim.py        SAM / ASAM / random-direction perturbation wrapper, BatchNorm freezing
│   ├── losses.py       ascent losses: cross-entropy, BiSAM (-log / tanh), margin
│   ├── metrics.py      accuracy, ECE, ε-sharpness, Hessian eigenvalue and trace, flip rate
│   ├── models.py       CIFAR ResNet-18 with adjustable width
│   └── data.py         CIFAR-10/100 loaders, fixed train/validation split, optional label noise
├── scripts/
│   ├── smoke.ps1 / smoke.sh               pipeline check on tiny random data (no download)
│   └── reproduce_report.ps1 / .sh         every command used for the report
└── requirements.txt
```

## Setup
```bash
pip install -r requirements.txt     # Python 3.10+; install the CUDA build of PyTorch if you have a GPU
```
On Windows use `py` instead of `python` (the commands below use `python`). CIFAR-10 downloads to `./data` on first use.

## Quick check (no download, CPU is fine)
```bash
python train.py --method bisam_log --epochs 1 --width 8 --fake_data --num_workers 0
bash scripts/smoke.sh          # Linux/macOS: every method, 2 seeds
powershell -File scripts/smoke.ps1    # Windows
```

## Reproduce the report
```bash
bash scripts/reproduce_report.sh                  # Linux/macOS (about 5 hours on a laptop GPU)
powershell -File scripts/reproduce_report.ps1     # Windows
```
This runs, in order: (1) tuning, 3 candidates per method; (2) final runs, 5 seeds; (3) the equal-radius control;
(4) the analysis commands. Results go to `results/<tag>/<run>/` (`results.json`, `history.json`, `model.pt`), and
`aggregate.py` writes `summary.csv`, `all_runs.csv` and `flatness_vs_generalization.png` into `results/<tag>/`.

Single runs:
```bash
python train.py --method sam --rho 0.05 --dataset cifar10 --epochs 15 --width 16 --budget grads --seed 1 --tag demo
python aggregate.py --tag demo
python aggregate.py --tag final_cifar10_noise0.0 --compare sam bisam_log     # paired + Welch tests
python aggregate.py --tag final_cifar10_noise0.0 --direction                 # within-model flip-rate comparison
python same_rho.py                                                           # equal-radius BiSAM vs SAM
```

## Methods (`--method`)
| name | perturbation (ascent) loss | update loss | gradients/step |
|---|---|---|---|
| `sgd` | none | cross-entropy | 1 |
| `sam` | cross-entropy | cross-entropy | 2 |
| `asam` | cross-entropy, adaptive norm (implemented, not used in the report) | cross-entropy | 2 |
| `bisam_log` | BiSAM Q with φ(x) = 1 − log(1 + e^(γ−x)), µ = 1 | cross-entropy | 2 |
| `bisam_tanh` | BiSAM Q with φ(x) = tanh(0.1x), µ = 10 (implemented, not used in the report) | cross-entropy | 2 |
| `margin` | max over j ≠ y of (z_j − z_y) | cross-entropy | 2 |
| `random` | random direction of norm ρ (implemented, not used in the report) | cross-entropy | 1 |

## Protocol
* **Equal compute:** equal numbers of forward+backward passes. `--epochs E` is the epoch count of a two-gradient method;
  SGD and `random` run 2E epochs. `--budget epochs` gives equal epochs instead.
* **Equal tuning:** 3 candidates per method (`--small_grid`): ρ in {0.02, 0.05, 0.1}, SGD learning rate in {0.05, 0.1, 0.2};
  seed 0, 5 epochs, chosen on a 5,000-image validation split. BiSAM's µ stays at the paper's value.
* **Fixed:** SGD momentum 0.9, weight decay 5e-4, batch 128, cosine learning-rate decay per step, crop and flip augmentation,
  fp32, ResNet-18 with base width 16. The train/validation split and any label noise depend only on a fixed seed.
* **Final runs:** seeds 1 to 5, last-epoch model, test set used only here.

## Measures
Test accuracy, loss and ECE (15 bins); training loss and generalization gap; top Hessian eigenvalue (power iteration)
and trace (Hutchinson); one-step ε-sharpness; and **flip rate** (the share of correctly classified training samples that become
wrong after a perturbation of radius ρ along the cross-entropy, BiSAM, margin or random direction). Sharpness and flip rate use 1,000 fixed
training samples in evaluation mode.

## Limitations (see the report for the full list)
Small model, short schedule and one dataset; models are far from converged. Five seeds and effects about as large as the
seed-to-seed spread. Single-seed, short tuning. Many uncorrected tests. One-step and sample-based sharpness measures.
The code was only run on one laptop GPU (Quadro T1000), so timings are noisy.

## References
* Xie, Latorre, Antonakopoulos, Pethick, Cevher. *Improving SAM Requires Rethinking its Optimization Formulation.* ICML 2024.
* Foret, Kleiner, Mobahi, Neyshabur. *Sharpness-Aware Minimization for Efficiently Improving Generalization.* ICLR 2021.
* Kwon, Kim, Park, Choi. *ASAM: Adaptive Sharpness-Aware Minimization for Scale-Invariant Learning of Deep Neural Networks.* ICML 2021.
