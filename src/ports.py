"""The four E1 boundary port ops, each mapping a (B, d_b) vector -> (B, d_b).

  Arm A  (free)             : identity.
  Arm B  (canonical-boring) : whiten (running mean/var, frozen at eval) then
                              multiply by a frozen orthonormal P (QR of a seeded
                              Gaussian); the SAME P is used in L and R.
  Arm B' (shared-init)      : identity (the shared gauge comes from init, not a
                              port op) -- use IdentityPort.
  Arm C  (phase port)       : whiten; view as 32 bands of 2D; L2-normalize each
                              band to unit norm (phase-only); apply a frozen
                              per-band rotation theta_i = base^(-2i/d_b).

Whitening stats are tracked in train() and frozen in eval(), exactly as the
E0-b bottleneck. P and the rotation frame are frozen buffers.
"""

import torch
import torch.nn as nn


class _Whiten(nn.Module):
    """Running mean/var normalization over (B, d); frozen at eval."""

    def __init__(self, d, momentum, eps):
        super().__init__()
        self.d, self.momentum, self.eps = d, momentum, eps
        self.register_buffer("running_mean", torch.zeros(d))
        self.register_buffer("running_var", torch.ones(d))

    def forward(self, x):
        if self.training:
            mean = x.detach().mean(0)
            var = x.detach().var(0, unbiased=False)
            m = self.momentum
            self.running_mean.mul_(1 - m).add_(m * mean)
            self.running_var.mul_(1 - m).add_(m * var)
            use_mean, use_var = mean, var
        else:
            use_mean, use_var = self.running_mean, self.running_var
        return (x - use_mean) / torch.sqrt(use_var + self.eps)


def _band_rotation_frame(d, n_bands, theta_base):
    """cos/sin per band for theta_i = theta_base^(-2i/d), i = 0..n_bands-1."""
    i = torch.arange(n_bands, dtype=torch.float64)
    theta = theta_base ** (-2.0 * i / d)
    return torch.cos(theta).float(), torch.sin(theta).float()


def _band_rotate(x, cos, sin, n_bands):
    """Rotate each contiguous 2D band of x by its band angle (orthogonal)."""
    b = x.shape[0]
    pairs = x.reshape(b, n_bands, 2)
    x0, x1 = pairs[..., 0], pairs[..., 1]
    r0 = cos * x0 - sin * x1
    r1 = sin * x0 + cos * x1
    return torch.stack([r0, r1], dim=-1).reshape(b, n_bands * 2)


class IdentityPort(nn.Module):
    def forward(self, x):
        return x


class WhitenOrthoPort(nn.Module):
    def __init__(self, d, seed, momentum, eps):
        super().__init__()
        self.whiten = _Whiten(d, momentum, eps)
        g = torch.Generator().manual_seed(seed)
        q, _ = torch.linalg.qr(torch.randn(d, d, generator=g))
        self.register_buffer("P", q)            # d x d orthonormal, shared L/R

    def forward(self, x):
        return self.whiten(x) @ self.P


class PhasePort(nn.Module):
    def __init__(self, d, n_bands, theta_base, momentum, eps, norm_eps):
        super().__init__()
        assert d == 2 * n_bands
        self.n_bands, self.norm_eps = n_bands, norm_eps
        self.whiten = _Whiten(d, momentum, eps)
        cos, sin = _band_rotation_frame(d, n_bands, theta_base)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x):
        w = self.whiten(x)
        pairs = w.reshape(w.shape[0], self.n_bands, 2)
        norm = pairs.norm(dim=-1, keepdim=True).clamp_min(self.norm_eps)
        u = (pairs / norm).reshape(w.shape[0], self.n_bands * 2)   # phase-only
        return _band_rotate(u, self.cos, self.sin, self.n_bands)


class WhitenRotatePort(nn.Module):
    """Arm Cm: whiten -> per-band rotation, WITHOUT unit normalization.
    (C minus the magnitude amputation -- magnitude-preserving phase port.)"""

    def __init__(self, d, n_bands, theta_base, momentum, eps):
        super().__init__()
        self.n_bands = n_bands
        self.whiten = _Whiten(d, momentum, eps)
        cos, sin = _band_rotation_frame(d, n_bands, theta_base)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x):
        return _band_rotate(self.whiten(x), self.cos, self.sin, self.n_bands)


class RotatePort(nn.Module):
    """Arm C': per-band rotation only (no whiten, no normalization). The shared
    value gauge comes from the codec init; this adds a frozen phase frame."""

    def __init__(self, d, n_bands, theta_base):
        super().__init__()
        self.n_bands = n_bands
        cos, sin = _band_rotation_frame(d, n_bands, theta_base)
        self.register_buffer("cos", cos)
        self.register_buffer("sin", sin)

    def forward(self, x):
        return _band_rotate(x, self.cos, self.sin, self.n_bands)


def make_port(arm, cfg):
    """Build the port op for an arm from config. Bp/Cp use identity/rotation;
    the shared-init (codec) for those arms is applied separately in the runner."""
    d = cfg["boundary"]["d_b"]
    pc = cfg["port"]
    if arm in ("A", "Bp", "ANCHOR", "ANCHOR_JITTER"):
        return IdentityPort()
    if arm == "B":
        return WhitenOrthoPort(d, pc["B_seed"], pc["whiten_momentum"], pc["whiten_eps"])
    if arm == "C":
        return PhasePort(d, pc["phase_bands"], pc["phase_theta_base"],
                         pc["whiten_momentum"], pc["whiten_eps"], pc["phase_eps"])
    if arm == "Cm":
        return WhitenRotatePort(d, pc["phase_bands"], pc["phase_theta_base"],
                                pc["whiten_momentum"], pc["whiten_eps"])
    if arm == "Cp":
        return RotatePort(d, pc["phase_bands"], pc["phase_theta_base"])
    raise ValueError(f"unknown arm {arm}")
