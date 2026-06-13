"""E1 datasets: f, g, h and their splits.

  f(a,b) = (a*b) mod p      g(c) = (c*c) mod p      h(a,b) = g(f(a,b))

Pair grid: all p*p (a,b) pairs, split 50/50 by pair with data_seed (fixed across
all arms and seeds). Part R's solo task uses all p values of c (no split, by
design). The calibration set is K pairs drawn from the
TRAIN half only, labeled with h.
"""

import numpy as np
import torch


def f_table(p):
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    return a, b, (a * b) % p


def make_pairs(p, train_frac, data_seed):
    """Return dict with train/eval pair tensors and their f- and h-labels."""
    a, b, f = f_table(p)
    h = (f * f) % p                          # g(f) = (a*b)^2 mod p
    x = np.stack([a, b], axis=1).astype(np.int64)
    n = x.shape[0]
    perm = np.random.default_rng(data_seed).permutation(n)
    n_tr = int(round(train_frac * n))
    tr, ev = perm[:n_tr], perm[n_tr:]
    t = lambda arr: torch.from_numpy(arr)
    return {
        "train_x": t(x[tr]), "train_f": t(f[tr].astype(np.int64)), "train_h": t(h[tr].astype(np.int64)),
        "eval_x": t(x[ev]), "eval_f": t(f[ev].astype(np.int64)), "eval_h": t(h[ev].astype(np.int64)),
    }


def make_g_dataset(p):
    """Part R solo task: all c in [0, p-1], label g(c). No split (A1)."""
    c = np.arange(p).astype(np.int64)
    g = ((c * c) % p).astype(np.int64)
    return torch.from_numpy(c), torch.from_numpy(g)


def make_calibration(pairs, k_pairs, calib_seed):
    """K pairs drawn from the TRAIN half only, labeled with h."""
    n = pairs["train_x"].shape[0]
    idx = np.random.default_rng(calib_seed).choice(n, size=min(k_pairs, n), replace=False)
    idx = np.sort(idx)
    return pairs["train_x"][idx], pairs["train_h"][idx]


def make_probe_batch(pairs, n_examples, eval_seed):
    """Fixed seam-SQS eval batch drawn from the EVAL half, labeled with h."""
    n = pairs["eval_x"].shape[0]
    idx = np.random.default_rng(eval_seed).choice(n, size=min(n_examples, n), replace=False)
    idx = np.sort(idx)
    return pairs["eval_x"][idx], pairs["eval_h"][idx]
