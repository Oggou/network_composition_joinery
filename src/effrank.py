"""Effective rank.

Pre-registered definition (do not modify):
  For a matrix M with singular values s_1..s_n:
    drop s_i < 1e-12 * s_max first
    p_i = s_i / sum(s_j)
    EffRank(M) = exp( -sum p_i * ln p_i )
"""

import numpy as np

REL_FLOOR = 1e-12  # drop singular values below this fraction of the largest


def effective_rank_from_singular_values(singular_values):
    """Effective rank from a 1-D array of singular values (already non-negative)."""
    s = np.asarray(singular_values, dtype=np.float64).ravel()
    s = s[s > 0.0]
    if s.size == 0:
        return 0.0
    s_max = s.max()
    if s_max <= 0.0:
        return 0.0
    s = s[s >= REL_FLOOR * s_max]
    total = s.sum()
    p = s / total
    entropy = -np.sum(p * np.log(p))
    return float(np.exp(entropy))


def effective_rank(matrix):
    """Effective rank of a (possibly rectangular) matrix via its singular values."""
    m = np.asarray(matrix, dtype=np.float64)
    s = np.linalg.svd(m, compute_uv=False)
    return effective_rank_from_singular_values(s)
