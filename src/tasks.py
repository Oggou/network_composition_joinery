"""Modular arithmetic dataset: a*b mod p, full cross of a,b in [0, p-1].

Input representation (documented implementation decision): each example is the
two-token sequence [a, b]; the model predicts c = (a*b) mod p, read at the
final sequence position. Vocabulary size = p (tokens are the operands).
"""

import numpy as np
import torch


def make_dataset(modulus, train_frac, data_seed):
    """Return (train_x, train_y, test_x, test_y) as torch long tensors on CPU.

    train_x / test_x have shape (N, 2) holding [a, b]; *_y have shape (N,).
    The train/test split is seeded by data_seed and is the SAME across model
    seeds (the split is part of the task definition, not model randomness).
    """
    p = modulus
    a = np.repeat(np.arange(p), p)          # 0,0,...,1,1,...
    b = np.tile(np.arange(p), p)            # 0,1,...,p-1,0,1,...
    x = np.stack([a, b], axis=1).astype(np.int64)
    y = ((a * b) % p).astype(np.int64)

    n = x.shape[0]
    rng = np.random.default_rng(data_seed)
    perm = rng.permutation(n)
    n_train = int(round(train_frac * n))
    tr, te = perm[:n_train], perm[n_train:]

    return (
        torch.from_numpy(x[tr]), torch.from_numpy(y[tr]),
        torch.from_numpy(x[te]), torch.from_numpy(y[te]),
    )


def make_eval_batch(modulus, n_examples, eval_batch_seed):
    """Fixed evaluation batch drawn from the FULL dataset (all a,b pairs).

    Deterministic given eval_batch_seed. Returns (x, y) torch long tensors.
    """
    p = modulus
    a = np.repeat(np.arange(p), p)
    b = np.tile(np.arange(p), p)
    x = np.stack([a, b], axis=1).astype(np.int64)
    y = ((a * b) % p).astype(np.int64)

    n = x.shape[0]
    rng = np.random.default_rng(eval_batch_seed)
    idx = rng.choice(n, size=min(n_examples, n), replace=False)
    idx.sort()
    return torch.from_numpy(x[idx]), torch.from_numpy(y[idx])
