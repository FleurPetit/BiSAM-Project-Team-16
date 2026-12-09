"""Ascent (perturbation) losses. The *descent* step always uses plain cross-entropy.

kind:
  ce          : cross-entropy (original SAM / ASAM ascent)
  bisam_log   : BiSAM (-log):  phi(x) = -log(1 + exp(gamma - x)) + 1, gamma = log(e - 1); default mu = 1
  bisam_tanh  : BiSAM (tanh):  phi(x) = tanh(alpha * x);                default mu = 10, alpha = 0.1
  margin      : max_{j != y} (z_j - z_y)  -- plain margin loss, control (positive iff misclassified)

BiSAM: Q(z, y) = (1/mu) * logsumexp_j( mu * phi(z_j - z_y) ), averaged over the batch
(Xie et al., ICML 2024, Eq. 11; the constant -log(K)/mu is dropped, it has no gradient).
"""
import math

import torch
import torch.nn.functional as F

GAMMA = math.log(math.e - 1)
DEFAULT_MU = {"bisam_log": 1.0, "bisam_tanh": 10.0}
ASCENT_KINDS = ("ce", "bisam_log", "bisam_tanh", "margin")


def ascent_loss(kind, logits, y, mu=None, alpha=0.1):
    logits = logits.float()
    if kind == "ce":
        return F.cross_entropy(logits, y)
    margins = logits - logits.gather(1, y[:, None])  # F_j = z_j - z_y, shape (B, K); F_y = 0
    if kind == "margin":
        return margins.scatter(1, y[:, None], float("-inf")).max(1).values.mean()
    mu = DEFAULT_MU[kind] if mu is None else mu
    if kind == "bisam_tanh":
        phi = torch.tanh(alpha * margins)
    elif kind == "bisam_log":
        phi = -F.softplus(GAMMA - margins) + 1.0
    else:
        raise ValueError(kind)
    return (torch.logsumexp(mu * phi, dim=1) / mu).mean()
