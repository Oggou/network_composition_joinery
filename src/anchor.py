"""Anchor table for E1.2: 97 x 64 frozen near-orthonormal codebook.

97 exactly-orthonormal vectors cannot exist in R^64, so the table is a seeded
Gaussian with each row L2-normalized (near-orthogonal at this dimension). The
max absolute off-diagonal cosine is reported as a sanity number.
"""

import torch


def build_anchor_table(seed, n_values, d_b):
    g = torch.Generator().manual_seed(seed)
    t = torch.randn(n_values, d_b, generator=g)
    return t / t.norm(dim=1, keepdim=True)


def max_offdiag_cosine(table):
    """Largest absolute cosine between distinct rows (rows are unit norm)."""
    cos = table @ table.t()
    cos.fill_diagonal_(0.0)
    return float(cos.abs().max())
