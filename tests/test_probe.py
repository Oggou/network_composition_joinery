import numpy as np

from probe import sqs_from_cov, union_covariance, evaluate_partition


def test_union_covariance_shape():
    data = {"a": np.random.default_rng(0).standard_normal((100, 5)),
            "b": np.random.default_rng(1).standard_normal((100, 7))}
    cov = union_covariance(data, ["a", "b"])
    assert cov.shape == (12, 12)


def test_block_diagonal_cov_gives_sqs_one():
    # Synthetic block-diagonal covariance with EXACT-zero cross block.
    # within blocks are rank-3 (eigenvalues 1,1,1) -> cross EffRank = 0 -> SQS = 1.
    block = np.diag([1.0, 1.0, 1.0, 0.0, 0.0])
    cov = np.zeros((10, 10))
    cov[:5, :5] = block
    cov[5:, 5:] = block
    res = sqs_from_cov(cov, np.arange(5), np.arange(5, 10))
    assert res["cross"] == 0.0
    assert abs(res["SQS"] - 1.0) < 1e-9


def test_iid_full_rank_gives_sqs_near_zero():
    # i.i.d. full-rank activations with unequal block widths: the cross-cov rank
    # is capped at the smaller block's width, so cross EffRank ~= min(within)
    # and SQS ~= 0. (Empirically ~0.00-0.05 for 64 vs 512 at N=2048.)
    rng = np.random.default_rng(0)
    n1, n2, N = 64, 512, 2048
    a = rng.standard_normal((N, n1 + n2))
    ac = a - a.mean(0, keepdims=True)
    cov = (ac.T @ ac) / (N - 1)
    res = sqs_from_cov(cov, np.arange(n1), np.arange(n1, n1 + n2))
    assert abs(res["SQS"]) < 0.15


def test_evaluate_partition_natural_vs_perm():
    rng = np.random.default_rng(0)
    a = rng.standard_normal((200, 8))
    ac = a - a.mean(0, keepdims=True)
    cov = (ac.T @ ac) / 199
    part = {"n1": 3, "n2": 5}
    nat = evaluate_partition(cov, part)
    perm = evaluate_partition(cov, part, perm=np.array([7, 0, 3, 1, 6, 2, 5, 4]))
    for r in (nat, perm):
        assert -1.0 <= r["SQS"] <= 1.0
        assert r["within1"] > 0 and r["within2"] > 0
