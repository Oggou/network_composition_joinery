import torch

from ports import (WhitenOrthoPort, PhasePort, WhitenRotatePort, RotatePort,
                   _Whiten, _band_rotate, _band_rotation_frame)


def test_B_P_orthonormal():
    port = WhitenOrthoPort(64, seed=4242, momentum=0.1, eps=1e-5)
    gram = port.P.t() @ port.P
    assert torch.allclose(gram, torch.eye(64), atol=1e-5)


def test_B_P_shared_for_same_seed():
    p1 = WhitenOrthoPort(64, 4242, 0.1, 1e-5)
    p2 = WhitenOrthoPort(64, 4242, 0.1, 1e-5)
    assert torch.allclose(p1.P, p2.P)   # SAME P in L and R


def test_C_bands_unit_norm_post_op():
    port = PhasePort(64, 32, 10000.0, 0.1, 1e-5, 1e-8)
    port.eval()
    out = port(torch.randn(8, 64))
    norms = out.reshape(8, 32, 2).norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_whitening_stats_freeze_at_eval():
    w = _Whiten(4, momentum=0.1, eps=1e-5)
    w.train()
    for _ in range(10):
        w(torch.randn(32, 4) * 3.0 + 1.0)
    mean_before = w.running_mean.clone()
    w.eval()
    w(torch.randn(16, 4) * 10.0 + 5.0)        # feeding data in eval...
    assert torch.allclose(mean_before, w.running_mean)   # ...must NOT update stats
    x = torch.randn(5, 4)
    assert torch.allclose(w(x), w(x))         # deterministic in eval


def test_band_rotation_preserves_band_norm():
    cos, sin = _band_rotation_frame(64, 32, 10000.0)
    x = torch.randn(8, 64)
    out = _band_rotate(x, cos, sin, 32)
    nin = x.reshape(8, 32, 2).norm(dim=-1)
    nout = out.reshape(8, 32, 2).norm(dim=-1)
    assert torch.allclose(nin, nout, atol=1e-5)   # rotation is orthogonal per band


def test_Cm_magnitude_preserving():
    # Cm = whiten -> rotate (no unit-norm): per-band magnitude of the whitened
    # vector is preserved by the rotation (unlike C, which destroys it).
    port = WhitenRotatePort(64, 32, 10000.0, 0.1, 1e-5)
    port.eval()
    x = torch.randn(8, 64)
    w = port.whiten(x)
    out = port(x)
    nw = w.reshape(8, 32, 2).norm(dim=-1)
    nout = out.reshape(8, 32, 2).norm(dim=-1)
    assert torch.allclose(nw, nout, atol=1e-5)


def test_Cprime_rotation_only_preserves_full_norm():
    port = RotatePort(64, 32, 10000.0)
    x = torch.randn(8, 64)
    out = port(x)
    assert torch.allclose(x.norm(dim=1), out.norm(dim=1), atol=1e-5)
