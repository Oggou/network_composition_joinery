import numpy as np

from align import linear_cka, matching_accuracy


def test_cka_self_is_one():
    x = np.random.default_rng(0).standard_normal((97, 64))
    assert abs(linear_cka(x, x) - 1.0) < 1e-10


def test_cka_scale_invariant():
    x = np.random.default_rng(1).standard_normal((50, 8))
    assert abs(linear_cka(x, 3.0 * x) - 1.0) < 1e-10


def test_matching_identity_is_one():
    z = np.random.default_rng(2).standard_normal((97, 64))
    assert matching_accuracy(z, z) == 1.0


def test_matching_permuted_codebook_is_chance():
    # A random row-permutation has, in expectation, one fixed point -> matching
    # accuracy ~ 1/97. Average over many draws to check the expectation.
    rng = np.random.default_rng(3)
    z = rng.standard_normal((97, 64))
    accs = [matching_accuracy(z, z[rng.permutation(97)]) for _ in range(300)]
    assert abs(np.mean(accs) - 1.0 / 97.0) < 0.01
