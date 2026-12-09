"""CIFAR-10/100 loaders with a fixed train/val split and optional symmetric label noise.

* The split and the label noise depend only on `split_seed` (NOT on the training seed), so every
  run and every method sees exactly the same data.
* Noise is applied to the training portion only; validation and test labels stay clean.
* Hyperparameters are tuned on `val`; `test` is only looked at for final numbers.
"""
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

STATS = {
    "cifar10": ((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616)),
    "cifar100": ((0.5071, 0.4865, 0.4409), (0.2673, 0.2564, 0.2762)),
}
NUM_CLASSES = {"cifar10": 10, "cifar100": 100}


class ArrayDS(Dataset):
    def __init__(self, data, targets, transform=None):
        self.data, self.targets, self.transform = data, np.asarray(targets).astype(np.int64), transform

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        img = Image.fromarray(self.data[i])
        if self.transform is not None:
            img = self.transform(img)
        return img, int(self.targets[i])


def _load_raw(name, root, train, fake):
    nc = NUM_CLASSES[name]
    if fake:  # tiny random dataset for smoke tests (no download)
        rng = np.random.RandomState(0 if train else 1)
        n = 1000 if train else 300
        return rng.randint(0, 256, (n, 32, 32, 3), dtype=np.uint8), rng.randint(0, nc, n)
    cls = datasets.CIFAR10 if name == "cifar10" else datasets.CIFAR100
    ds = cls(root, train=train, download=True)
    return ds.data, np.array(ds.targets)


def symmetric_noise(targets, idx, frac, nc, rng):
    """Flip a fraction of the labels at `idx` to a uniformly random *different* class."""
    t = targets.copy()
    if frac <= 0:
        return t
    chosen = rng.choice(idx, int(frac * len(idx)), replace=False)
    t[chosen] = (t[chosen] + rng.randint(1, nc, len(chosen))) % nc
    return t


def get_loaders(name, root="./data", batch_size=128, label_noise=0.0, split_seed=0,
                num_workers=4, fake=False):
    nc = NUM_CLASSES[name]
    mean, std = STATS[name]
    norm = transforms.Compose([transforms.ToTensor(), transforms.Normalize(mean, std)])
    aug = transforms.Compose([transforms.RandomCrop(32, padding=4),
                              transforms.RandomHorizontalFlip(), norm])

    x_tr, y_tr = _load_raw(name, root, True, fake)
    x_te, y_te = _load_raw(name, root, False, fake)

    rng = np.random.RandomState(split_seed)
    perm = rng.permutation(len(x_tr))
    n_val = 200 if fake else 5000
    val_idx, train_idx = perm[:n_val], perm[n_val:]
    y_noisy = symmetric_noise(y_tr, train_idx, label_noise, nc, rng)

    ds_train = ArrayDS(x_tr, y_noisy, aug)       # augmented, noisy labels  -> training
    ds_train_eval = ArrayDS(x_tr, y_noisy, norm)  # no augmentation, noisy   -> train metrics / sharpness
    ds_clean = ArrayDS(x_tr, y_tr, norm)          # no augmentation, clean   -> validation
    ds_test = ArrayDS(x_te, y_te, norm)

    pin = torch.cuda.is_available()
    kw = dict(num_workers=num_workers, pin_memory=pin, persistent_workers=num_workers > 0)
    return dict(
        train=DataLoader(Subset(ds_train, train_idx), batch_size, shuffle=True, drop_last=True, **kw),
        train_eval=DataLoader(Subset(ds_train_eval, train_idx), 500, shuffle=False, **kw),
        val=DataLoader(Subset(ds_clean, val_idx), 500, shuffle=False, **kw),
        test=DataLoader(ds_test, 500, shuffle=False, **kw),
        num_classes=nc,
        actual_noise=float((y_noisy[train_idx] != y_tr[train_idx]).mean()),
    )
