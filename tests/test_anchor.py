import torch

from anchor import build_anchor_table, max_offdiag_cosine


def test_anchor_rows_unit_norm():
    t = build_anchor_table(4242, 97, 64)
    assert t.shape == (97, 64)
    assert torch.allclose(t.norm(dim=1), torch.ones(97), atol=1e-5)


def test_anchor_seeded_reproducible():
    a = build_anchor_table(4242, 97, 64)
    b = build_anchor_table(4242, 97, 64)
    c = build_anchor_table(4243, 97, 64)
    assert torch.allclose(a, b)
    assert not torch.allclose(a, c)


def test_anchor_near_orthogonal():
    # 97 vectors in R^64 cannot be orthogonal, but rows should be far from
    # collinear. (Observed max off-diagonal |cosine| ~ 0.48 for seed 4242.)
    t = build_anchor_table(4242, 97, 64)
    assert max_offdiag_cosine(t) < 0.7
