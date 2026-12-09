"""SAM-family optimizers implemented as a thin wrapper around a base optimizer.

Methods (all share the same base SGD+momentum optimizer):
  sam    : Foret et al., 2021.   e = rho * g / ||g||
  asam   : Kwon et al., 2021.    e = rho * (|w|^2 * g) / || |w| * g ||   (scale-invariant)
  random : control.              e = rho * n / ||n||, n ~ N(0, I)  (random direction, same radius)

Usage per step (sam / asam):
    loss(model(x), y).backward();  opt.first_step()      # climb to w + e
    base.zero_grad();  loss(model(x), y).backward();  opt.second_step()   # restore w, update
For `random`, call first_step() directly (no gradient needed), then backward, then second_step().
"""
from contextlib import contextmanager

import torch
import torch.nn as nn

# Number of forward+backward passes per training step (used for equal-compute budgets).
GRAD_COST = {"sgd": 1, "sam": 2, "asam": 2, "random": 1,
             "bisam_log": 2, "bisam_tanh": 2, "margin": 2}


class PerturbedOptimizer:
    def __init__(self, base_optimizer, mode="sam", rho=0.05, eps=1e-12):
        assert mode in ("sam", "asam", "random")
        self.base = base_optimizer
        self.mode = mode
        self.rho = rho
        self.eps = eps
        self._e = {}

    def _params(self):
        return [p for g in self.base.param_groups for p in g["params"] if p.requires_grad]

    @torch.no_grad()
    def first_step(self):
        params = self._params()
        if self.mode == "random":
            dirs = [torch.randn_like(p) for p in params]
            norm = torch.norm(torch.stack([d.norm(2) for d in dirs]), 2)
            es = [d * (self.rho / (norm + self.eps)) for d in dirs]
        else:
            params = [p for p in params if p.grad is not None]
            if self.mode == "sam":
                norm = torch.norm(torch.stack([p.grad.norm(2) for p in params]), 2)
                es = [p.grad * (self.rho / (norm + self.eps)) for p in params]
            else:  # asam
                norm = torch.norm(torch.stack([(p.abs() * p.grad).norm(2) for p in params]), 2)
                es = [p * p * p.grad * (self.rho / (norm + self.eps)) for p in params]
        self._e = {}
        for p, e in zip(params, es):
            p.add_(e)
            self._e[p] = e

    @torch.no_grad()
    def second_step(self):
        for p, e in self._e.items():
            p.sub_(e)  # back to the original weights
        self._e = {}
        self.base.step()  # update with the gradient computed at the perturbed point


@contextmanager
def freeze_bn_stats(model):
    """Don't update BatchNorm running stats during the second (perturbed) forward pass."""
    saved = {}
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            saved[m] = m.momentum
            m.momentum = 0.0
    try:
        yield
    finally:
        for m, mom in saved.items():
            m.momentum = mom
