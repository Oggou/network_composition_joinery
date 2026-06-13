import numpy as np

from effrank import effective_rank, effective_rank_from_singular_values


def test_rank3_equal_singular_values():
    # singular values (1,1,1,0,0) -> EffRank exactly 3.0
    s = np.array([1.0, 1.0, 1.0, 0.0, 0.0])
    assert abs(effective_rank_from_singular_values(s) - 3.0) < 1e-6


def test_identity_5x5():
    assert abs(effective_rank(np.eye(5)) - 5.0) < 1e-6


def test_rank3_matrix_form():
    # diagonal matrix with singular values 1,1,1,0,0
    m = np.diag([1.0, 1.0, 1.0, 0.0, 0.0])
    assert abs(effective_rank(m) - 3.0) < 1e-6


def test_tiny_values_below_floor_dropped():
    # one dominant singular value plus values below 1e-12 * s_max -> EffRank ~1
    s = np.array([1.0, 1e-15, 1e-15])
    assert abs(effective_rank_from_singular_values(s) - 1.0) < 1e-6


def test_all_zero_returns_zero():
    assert effective_rank_from_singular_values(np.zeros(4)) == 0.0
