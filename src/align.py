"""Alignment diagnostics (anti-interface-hacking): linear CKA and cosine
nearest-neighbour matching accuracy between the two value codebooks."""

import numpy as np


def linear_cka(x, y):
    """Linear CKA between x (n,d1) and y (n,d2), both centered over rows."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    hsic_xy = np.linalg.norm(y.T @ x, ord="fro") ** 2
    hsic_xx = np.linalg.norm(x.T @ x, ord="fro")
    hsic_yy = np.linalg.norm(y.T @ y, ord="fro")
    denom = hsic_xx * hsic_yy
    if denom == 0.0:
        return 0.0
    return float(hsic_xy / denom)


def matching_accuracy(z_l, z_r):
    """For each row v of z_l, nearest row of z_r by cosine similarity; fraction
    where the nearest index is v itself."""
    a = np.asarray(z_l, dtype=np.float64)
    b = np.asarray(z_r, dtype=np.float64)
    a = a / (np.linalg.norm(a, axis=1, keepdims=True) + 1e-12)
    b = b / (np.linalg.norm(b, axis=1, keepdims=True) + 1e-12)
    sim = a @ b.T                       # (V, V) cosine similarities
    nn = sim.argmax(axis=1)
    return float(np.mean(nn == np.arange(a.shape[0])))
