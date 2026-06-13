import numpy as np

from partitions import transformer_partitions, mlp_partitions, random_perms


def test_transformer_partition_counts_and_sizes():
    parts = transformer_partitions(n_layers=4, d_model=128, d_mlp=512)
    # 3 layer cuts + 4 heads-vs-mlp + 4 mlp-halves
    assert len(parts) == 3 + 4 + 4
    for p in parts:
        assert p["n1"] > 0 and p["n2"] > 0


def test_layer_cut_union_width_matches_blocks():
    parts = transformer_partitions(n_layers=4, d_model=128, d_mlp=512)
    cut = next(p for p in parts if p["kind"] == "layer_cut_1_2")
    # union is the 4 residual blocks -> 4 * 128 = 512 units
    assert cut["n1"] + cut["n2"] == 4 * 128
    assert cut["n1"] == 2 * 128 and cut["n2"] == 2 * 128


def test_heads_vs_mlp_sizes():
    parts = transformer_partitions(n_layers=4, d_model=128, d_mlp=512)
    hv = next(p for p in parts if p["kind"] == "heads_vs_mlp_b0")
    assert hv["n1"] == 128 and hv["n2"] == 512


def test_mlp_model_has_no_heads_partition():
    parts = mlp_partitions(n_layers=4, width=512)
    assert all("heads" not in p["kind"] for p in parts)
    assert len(parts) == 3 + 4


def test_random_perms_partition_disjointly():
    part = {"kind": "x", "blocks": ["a"], "n1": 30, "n2": 70}
    perms = random_perms(part, n_random=20, seed=0)
    assert len(perms) == 20
    total = part["n1"] + part["n2"]
    for perm in perms:
        assert sorted(perm.tolist()) == list(range(total))   # a true permutation
        b1, b2 = set(perm[:30].tolist()), set(perm[30:].tolist())
        assert len(b1) == 30 and len(b2) == 70
        assert b1.isdisjoint(b2)                              # no unit in both blocks


def test_random_perms_seeded_reproducible():
    part = {"kind": "x", "blocks": ["a"], "n1": 10, "n2": 10}
    a = random_perms(part, n_random=5, seed=123)
    b = random_perms(part, n_random=5, seed=123)
    c = random_perms(part, n_random=5, seed=124)
    assert all(np.array_equal(x, y) for x, y in zip(a, b))
    assert not all(np.array_equal(x, y) for x, y in zip(a, c))
