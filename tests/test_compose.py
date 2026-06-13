import torch
import torch.nn as nn

from compose import stats_correction_accuracy, make_glue


class _ToyL(nn.Module):
    """Stand-in Part L whose boundary just looks up a fixed per-x vector."""
    def __init__(self, table):
        super().__init__()
        self.table = table
    def boundary(self, x):
        return self.table[x[:, 0]]


class _ToyR(nn.Module):
    """Stand-in Part R: encode(c) is a fixed code; body classifies by nearest
    code (argmax of -distance), so it is correct iff its input matches code[c]."""
    def __init__(self, codes):
        super().__init__()
        self.codes = codes
    def encode(self, c):
        return self.codes[c]
    def body(self, z):
        d = torch.cdist(z, self.codes)
        return -d


def test_stats_correction_recovers_shifted_scaled_codes():
    # R expects codes; L emits the SAME codes but shifted+scaled per dimension.
    # The parameter-free affine correction should undo it and recover accuracy.
    torch.manual_seed(0)
    V, d = 97, 64
    codes = torch.randn(V, d)
    shift, scale = torch.randn(d) * 5, torch.rand(d) * 3 + 0.5
    L = _ToyL(codes * scale + shift)
    R = _ToyR(codes)
    c_all = torch.arange(V)
    x = torch.stack([torch.arange(V), torch.zeros(V, dtype=torch.long)], dim=1)
    acc = stats_correction_accuracy(L, R, x, c_all, x, c_all, torch.device("cpu"))
    assert acc > 0.95


def test_glue_identity_init():
    g = make_glue("B", 64)
    z = torch.randn(4, 64)
    assert torch.allclose(g(z), z, atol=1e-6)   # linear glue starts at identity
