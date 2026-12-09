"""Train one model with SGD / SAM / ASAM / BiSAM / margin-ascent / random-perturbation and evaluate it.

Equal-compute protocol (--budget grads, default):
  `--epochs E` is the epoch count of a 2-gradient method (SAM/ASAM). Methods that use 1 forward+backward
  per step (SGD, random) get E * 2 / cost epochs, so every method uses the same number of
  forward+backward passes. With --budget epochs every method trains for exactly E epochs.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F

from src.data import get_loaders
from src.losses import ascent_loss
from src.metrics import (eps_sharpness, evaluate, fixed_batches, flip_rate, hessian_top_eig,
                         hessian_trace)
from src.models import ResNet18
from src.optim import GRAD_COST, PerturbedOptimizer, freeze_bn_stats


def parse():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="cifar10", choices=["cifar10", "cifar100"])
    p.add_argument("--method", default="sgd", choices=["sgd", "sam", "asam", "random", "bisam_log", "bisam_tanh", "margin"])
    p.add_argument("--rho", type=float, default=0.05)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--mu", type=float, default=None, help="BiSAM mu (default: paper values 1 / 10)")
    p.add_argument("--alpha", type=float, default=0.1, help="BiSAM(tanh) alpha")
    p.add_argument("--momentum", type=float, default=0.9)
    p.add_argument("--wd", type=float, default=5e-4)
    p.add_argument("--bs", type=int, default=128)
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--budget", default="grads", choices=["grads", "epochs"])
    p.add_argument("--width", type=int, default=32, help="ResNet-18 base width (64 = standard)")
    p.add_argument("--label_noise", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--amp", action="store_true", help="bf16 autocast during training (not in metrics)")
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--data_root", default="./data")
    p.add_argument("--out", default="results")
    p.add_argument("--tag", default="default")
    p.add_argument("--fake_data", action="store_true", help="tiny random data, for smoke tests")
    p.add_argument("--no_hessian", action="store_true")
    p.add_argument("--skip_existing", action="store_true", help="exit if this run already has results.json")
    p.add_argument("--channels_last", action="store_true", help="channels_last memory format (tensor-core GPUs)")
    return p.parse_args()


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def main():
    a = parse()
    set_seed(a.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    epochs = a.epochs if a.budget == "epochs" else max(1, round(a.epochs * 2 / GRAD_COST[a.method]))
    rho_tag = "" if a.method == "sgd" else f"_rho{a.rho}"
    if a.mu is not None:
        rho_tag += f"_mu{a.mu}"
    name = f"{a.dataset}_{a.method}{rho_tag}_lr{a.lr}_n{a.label_noise}_{a.budget}{a.epochs}_s{a.seed}"
    run_dir = os.path.join(a.out, a.tag, name)
    if a.skip_existing and os.path.exists(os.path.join(run_dir, "results.json")):
        print(f"[{name}] already done, skipping")
        return
    os.makedirs(run_dir, exist_ok=True)
    print(f"[{name}] device={dev} epochs={epochs}")

    dl = get_loaders(a.dataset, a.data_root, a.bs, a.label_noise, 0, a.num_workers, a.fake_data)
    torch.backends.cudnn.benchmark = True
    mf = torch.channels_last if a.channels_last else torch.contiguous_format
    model = ResNet18(dl["num_classes"], a.width).to(dev).to(memory_format=mf)
    base = torch.optim.SGD(model.parameters(), lr=a.lr, momentum=a.momentum, weight_decay=a.wd)
    mode = {"asam": "asam", "random": "random"}.get(a.method, "sam")
    kind = {"sam": "ce", "asam": "ce"}.get(a.method, a.method)  # ascent-loss kind for sam-like methods
    sam = None if a.method == "sgd" else PerturbedOptimizer(base, mode, a.rho)

    steps_per_epoch = len(dl["train"])
    total_steps = epochs * steps_per_epoch
    amp = lambda: torch.autocast(dev.type, dtype=torch.bfloat16, enabled=a.amp)

    history, step, t0 = [], 0, time.time()
    for ep in range(epochs):
        model.train()
        run_loss = torch.zeros((), device=dev)
        for x, y in dl["train"]:
            x = x.to(dev, non_blocking=True).contiguous(memory_format=mf)
            y = y.to(dev, non_blocking=True)
            lr = 0.5 * a.lr * (1 + math.cos(math.pi * step / total_steps))  # cosine, per step
            for g in base.param_groups:
                g["lr"] = lr
            base.zero_grad(set_to_none=True)

            if a.method == "sgd":
                with amp():
                    loss = F.cross_entropy(model(x), y)
                loss.backward()
                base.step()
            elif a.method == "random":
                sam.first_step()
                with amp():
                    loss = F.cross_entropy(model(x), y)
                loss.backward()
                sam.second_step()
            else:  # sam / asam / bisam_* / margin: ascent loss for the perturbation, CE for the descent
                with amp():
                    logits = model(x)
                loss = F.cross_entropy(logits.float(), y)  # CE at w (logged, and ascent loss for sam/asam)
                asc = loss if kind == "ce" else ascent_loss(kind, logits, y, a.mu, a.alpha)
                asc.backward()
                sam.first_step()
                base.zero_grad(set_to_none=True)
                with freeze_bn_stats(model), amp():
                    F.cross_entropy(model(x), y).backward()
                sam.second_step()

            run_loss += loss.detach().float()
            step += 1

        tr_loss = run_loss.item() / steps_per_epoch
        val = evaluate(model, dl["val"], dev)
        history.append(dict(epoch=ep + 1, train_loss=tr_loss, val_acc=val["acc"],
                            val_loss=val["loss"], time=time.time() - t0))
        print(f"  ep {ep + 1:3d}/{epochs} loss {tr_loss:.4f} val_acc {val['acc']:.4f}", flush=True)
        if not math.isfinite(tr_loss):
            print("  diverged, stopping")
            break

    train_time = time.time() - t0

    # ---------- final evaluation ----------
    res = dict(args=vars(a), epochs_run=epochs, train_time=train_time, actual_noise=dl["actual_noise"])
    for split in ["train_eval", "val", "test"]:
        res[split] = evaluate(model, dl[split], dev)
    if math.isfinite(res["train_eval"]["loss"]):
        batches = fixed_batches(dl["train_eval"], dev, n_batches=2)
        res["sharp_0.05"] = eps_sharpness(model, batches, 0.05)
        res["sharp_0.1"] = eps_sharpness(model, batches, 0.1)
        res["sharp_asam_1.0"] = eps_sharpness(model, batches, 1.0, adaptive=True)
        torch.manual_seed(1234)
        res["flip"] = {}
        for rho in (0.05, 0.1):
            for nm, k in [("ce", "ce"), ("bisam", "bisam_log"), ("margin", "margin"), ("rand", None)]:
                asc = None if k is None else (lambda lg, yy, k=k: ascent_loss(k, lg, yy))
                res["flip"][f"{nm}_{rho}"] = flip_rate(model, batches, rho, asc)
        if not a.no_hessian:
            res["hess_eig"] = hessian_top_eig(model, batches)
            res["hess_trace"] = hessian_trace(model, batches)

    with open(os.path.join(run_dir, "results.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(run_dir, "history.json"), "w") as f:
        json.dump(history, f)
    torch.save(model.state_dict(), os.path.join(run_dir, "model.pt"))
    print(f"  test_acc {res['test']['acc']:.4f}  ece {res['test']['ece']:.4f}  "
          f"hess_eig {res.get('hess_eig', float('nan')):.2f}  time {train_time:.0f}s")


if __name__ == "__main__":
    main()
