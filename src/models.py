"""Model definitions: a small transformer (optionally with the E0-b induced
seam) and a 4-layer MLP, both for the modular-arithmetic task.

Activation capture
------------------
When forward(x, capture=True) is called, each model fills self.cache, an ordered
dict mapping a block name -> the activation tensor still attached to the graph.
The probe reads these tensors for the activation covariance and calls
torch.autograd.grad on them for the gradient covariance.

Transformer captured blocks (per layer L, head-structured where noted):
    resid_L : residual-stream output of block L            (B, S, d_model)
    attn_L  : per-head attention output z, pre-W_O, 4 heads concatenated
              (head-structured units)                       (B, S, d_model)
    mlp_L   : MLP hidden activation (post-nonlinearity)      (B, S, d_mlp)
MLP captured blocks:
    hidden_L: hidden activation (post-nonlinearity) of layer L   (B, width)
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# E0-b induced seam: whitened, frozen orthonormal bottleneck.
# --------------------------------------------------------------------------- #
class WhitenedBottleneck(nn.Module):
    """Replace the residual stream r with P P^T whiten(r).

    whiten = (r - running_mean) / sqrt(running_var + eps), tracked like
    BatchNorm (no affine). P is a frozen d_model x dim orthonormal matrix
    (columns), the QR factor of a seeded Gaussian. The stream stays d_model-
    dimensional but is forced through a rank-`dim` projection -> induced seam.
    """

    def __init__(self, d_model, dim, momentum, eps, seed):
        super().__init__()
        self.d_model = d_model
        self.dim = dim
        self.momentum = momentum
        self.eps = eps
        g = torch.Generator().manual_seed(seed)
        gauss = torch.randn(d_model, dim, generator=g)
        q, _ = torch.linalg.qr(gauss)           # q: d_model x dim, orthonormal cols
        self.register_buffer("P", q)
        self.register_buffer("running_mean", torch.zeros(d_model))
        self.register_buffer("running_var", torch.ones(d_model))

    def forward(self, x):
        # x: (B, S, d_model). Track stats over batch*seq when training.
        if self.training:
            flat = x.detach().reshape(-1, self.d_model)
            mean = flat.mean(0)
            var = flat.var(0, unbiased=False)
            m = self.momentum
            self.running_mean.mul_(1 - m).add_(m * mean)
            self.running_var.mul_(1 - m).add_(m * var)
            use_mean, use_var = mean, var
        else:
            use_mean, use_var = self.running_mean, self.running_var
        whitened = (x - use_mean) / torch.sqrt(use_var + self.eps)
        return (whitened @ self.P) @ self.P.t()   # 128 -> dim -> 128


# --------------------------------------------------------------------------- #
# Transformer
# --------------------------------------------------------------------------- #
class TransformerBlock(nn.Module):
    def __init__(self, d_model, n_heads, d_mlp):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.wo = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_mlp)
        self.fc2 = nn.Linear(d_mlp, d_model)

    def forward(self, x):
        B, S, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).reshape(B, S, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]   # (B,S,H,hd)
        q = q.transpose(1, 2)   # (B,H,S,hd)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        att = F.softmax(att, dim=-1)                          # non-causal
        z = att @ v                                           # (B,H,S,hd)
        z = z.transpose(1, 2).reshape(B, S, D)                # per-head outputs concatenated
        x = x + self.wo(z)
        h2 = self.ln2(x)
        hidden = F.relu(self.fc1(h2))                         # MLP hidden activation
        x = x + self.fc2(hidden)
        return x, z, hidden


class TinyTransformer(nn.Module):
    def __init__(self, vocab, n_classes, d_model, n_heads, n_layers, mlp_ratio,
                 seq_len, bottleneck=None):
        """bottleneck: None, or dict {after_block, dim, momentum, eps, seed}."""
        super().__init__()
        d_mlp = d_model * mlp_ratio
        self.tok_emb = nn.Embedding(vocab, d_model)
        self.pos_emb = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d_model, n_heads, d_mlp) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, n_classes)
        self.bottleneck = None
        self.bottleneck_after = None
        if bottleneck is not None:
            self.bottleneck = WhitenedBottleneck(
                d_model, bottleneck["dim"], bottleneck["momentum"],
                bottleneck["eps"], bottleneck["seed"])
            self.bottleneck_after = bottleneck["after_block"]
        self.cache = OrderedDict()

    def forward(self, x, capture=False):
        self.cache = OrderedDict()
        B, S = x.shape
        pos = torch.arange(S, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        for i, block in enumerate(self.blocks):
            h, z, hidden = block(h)
            if capture:
                self.cache[f"attn_{i}"] = z
                self.cache[f"mlp_{i}"] = hidden
                self.cache[f"resid_{i}"] = h
            # Induced seam: applied at the layer interface AFTER block index
            # (after_block - 1), i.e. the "layer-2/layer-3 interface" with
            # 1-indexed layers means after the 2nd block.
            if self.bottleneck is not None and (i + 1) == self.bottleneck_after:
                h = self.bottleneck(h)
        logits = self.head(self.ln_f(h[:, -1, :]))
        return logits


# --------------------------------------------------------------------------- #
# MLP
# --------------------------------------------------------------------------- #
class MLPModel(nn.Module):
    """4-layer MLP on the same task. Operands are one-hot encoded and
    concatenated (2*vocab inputs)."""

    def __init__(self, vocab, n_classes, n_layers, width):
        super().__init__()
        self.vocab = vocab
        layers = []
        in_dim = 2 * vocab
        self.fcs = nn.ModuleList()
        for _ in range(n_layers):
            self.fcs.append(nn.Linear(in_dim, width))
            in_dim = width
        self.head = nn.Linear(width, n_classes)
        self.cache = OrderedDict()

    def forward(self, x, capture=False):
        self.cache = OrderedDict()
        a = F.one_hot(x[:, 0], self.vocab).float()
        b = F.one_hot(x[:, 1], self.vocab).float()
        h = torch.cat([a, b], dim=1)
        for i, fc in enumerate(self.fcs):
            h = F.relu(fc(h))
            if capture:
                self.cache[f"hidden_{i}"] = h
        return self.head(h)
