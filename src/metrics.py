"""Evaluation + sharpness metrics. All sharpness metrics run in eval mode (BN uses running stats)
on a fixed set of training batches (training objective, no augmentation), without autocast."""
import torch
import torch.nn.functional as F


def ece_score(conf, correct, n_bins=15):
    bins = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(bins[:-1], bins[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += m.float().mean().item() * abs(correct[m].float().mean().item() - conf[m].mean().item())
    return ece


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns loss, accuracy, and Expected Calibration Error (15 bins) on a loader."""
    model.eval()
    logits, ys = [], []
    for x, y in loader:
        logits.append(model(x.to(device, non_blocking=True)).float().cpu())
        ys.append(y)
    logits, y = torch.cat(logits), torch.cat(ys)
    probs = logits.softmax(1)
    conf, pred = probs.max(1)
    return dict(
        loss=F.cross_entropy(logits, y).item(),
        acc=(pred == y).float().mean().item(),
        ece=ece_score(conf, pred == y),
    )


def fixed_batches(loader, device, n_batches=2):
    out = []
    for i, (x, y) in enumerate(loader):
        if i >= n_batches:
            break
        out.append((x.to(device), y.to(device)))
    return out


def _params(model):
    return [p for p in model.parameters() if p.requires_grad]


def eps_sharpness(model, batches, rho, adaptive=False):
    """One-step epsilon-sharpness: mean over batches of L(w + e) - L(w),
    with e = rho * g/||g|| (SAM) or the ASAM-normalised perturbation if adaptive=True."""
    model.eval()
    params = _params(model)
    vals = []
    for x, y in batches:
        loss0 = F.cross_entropy(model(x), y)
        grads = torch.autograd.grad(loss0, params)
        with torch.no_grad():
            if adaptive:
                norm = torch.norm(torch.stack([(p.abs() * g).norm(2) for p, g in zip(params, grads)]), 2)
                es = [p * p * g * (rho / (norm + 1e-12)) for p, g in zip(params, grads)]
            else:
                norm = torch.norm(torch.stack([g.norm(2) for g in grads]), 2)
                es = [g * (rho / (norm + 1e-12)) for g in grads]
            for p, e in zip(params, es):
                p.add_(e)
            loss1 = F.cross_entropy(model(x), y)
            for p, e in zip(params, es):
                p.sub_(e)
        vals.append((loss1 - loss0.detach()).item())
    return sum(vals) / len(vals)


def _hvp(model, batches, vecs):
    params = _params(model)
    out = [torch.zeros_like(p) for p in params]
    for x, y in batches:
        loss = F.cross_entropy(model(x), y)
        grads = torch.autograd.grad(loss, params, create_graph=True)
        gv = sum((g * v).sum() for g, v in zip(grads, vecs))
        hv = torch.autograd.grad(gv, params)
        for o, h in zip(out, hv):
            o += h.detach() / len(batches)
    return out


def _dot(a, b):
    return sum((x * y).sum() for x, y in zip(a, b)).item()


def hessian_top_eig(model, batches, iters=20, seed=0):
    """Largest Hessian eigenvalue of the training loss via power iteration on Hessian-vector products."""
    model.eval()
    params = _params(model)
    g = torch.Generator(device=params[0].device).manual_seed(seed)
    v = [torch.randn(p.shape, device=p.device, generator=g) for p in params]
    n = _dot(v, v) ** 0.5
    v = [x / n for x in v]
    eig = 0.0
    for _ in range(iters):
        hv = _hvp(model, batches, v)
        eig = _dot(v, hv)
        n = _dot(hv, hv) ** 0.5 + 1e-12
        v = [x / n for x in hv]
    return eig


def hessian_trace(model, batches, n_samples=10, seed=0):
    """Hutchinson estimate of tr(H) with Rademacher probes."""
    model.eval()
    params = _params(model)
    g = torch.Generator(device=params[0].device).manual_seed(seed)
    est = []
    for _ in range(n_samples):
        v = [torch.randint(0, 2, p.shape, device=p.device, generator=g).float() * 2 - 1 for p in params]
        est.append(_dot(v, _hvp(model, batches, v)))
    return sum(est) / len(est)


def flip_rate(model, batches, rho, ascent=None):
    """0-1 sharpness: among samples correctly classified at w, the fraction misclassified at w + e,
    where e = rho * g/||g|| and g is the gradient of `ascent(logits, y)` (a scalar loss).
    ascent=None uses a random direction of norm rho (reference). Eval mode, fixed batches."""
    model.eval()
    params = _params(model)
    flipped, correct = 0, 0
    for x, y in batches:
        logits = model(x)
        ok = logits.argmax(1) == y
        if ascent is None:
            dirs = [torch.randn_like(p) for p in params]
        else:
            dirs = [g.detach() for g in torch.autograd.grad(ascent(logits, y), params)]
        with torch.no_grad():
            norm = torch.norm(torch.stack([d.norm(2) for d in dirs]), 2)
            es = [d * (rho / (norm + 1e-12)) for d in dirs]
            for p, e in zip(params, es):
                p.add_(e)
            pred1 = model(x).argmax(1)
            for p, e in zip(params, es):
                p.sub_(e)
        flipped += (ok & (pred1 != y)).sum().item()
        correct += ok.sum().item()
    return flipped / max(correct, 1)
