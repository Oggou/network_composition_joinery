"""Part L, Part R, the monolith, and the Arm-B' shared autoencoder.

Reuses the E0 TransformerBlock (src/models.py) for L's body and TinyTransformer
for the monolith.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from models import TransformerBlock, TinyTransformer


# --------------------------------------------------------------------------- #
# Part L: E0 transformer (2 layers) -> last token -> linear 128->64 -> port.
# --------------------------------------------------------------------------- #
class PartL(nn.Module):
    def __init__(self, cfg, port):
        super().__init__()
        c = cfg["partL"]
        d = c["d_model"]
        d_mlp = d * c["mlp_ratio"]
        vocab = cfg["task"]["modulus"]
        self.tok_emb = nn.Embedding(vocab, d)
        self.pos_emb = nn.Embedding(c["seq_len"], d)
        self.blocks = nn.ModuleList(
            [TransformerBlock(d, c["n_heads"], d_mlp) for _ in range(c["n_layers"])])
        self.ln_f = nn.LayerNorm(d)
        self.readout = nn.Linear(d, cfg["boundary"]["d_b"])
        self.port = port
        self.probe = nn.Linear(cfg["boundary"]["d_b"], vocab)
        self.noise_std = cfg["boundary"]["noise_std"]

    def boundary(self, x):
        """z_L (B, d_b). Boundary noise added only in train() mode (solo)."""
        pos = torch.arange(x.shape[1], device=x.device).unsqueeze(0)
        h = self.tok_emb(x) + self.pos_emb(pos)
        for block in self.blocks:
            h, _, _ = block(h)
        feat = self.ln_f(h)[:, -1, :]
        z = self.port(self.readout(feat))
        if self.training:
            z = z + self.noise_std * torch.randn_like(z)
        return z

    def forward(self, x):
        """Solo training forward: probe on the (noised) boundary -> f logits."""
        return self.probe(self.boundary(x))


# --------------------------------------------------------------------------- #
# Part R: embedding table -> port (input encoder) -> MLP 64->256->256->97.
# Composition feeds the MLP body directly from the glue.
# --------------------------------------------------------------------------- #
class PartR(nn.Module):
    def __init__(self, cfg, port):
        super().__init__()
        d_b = cfg["boundary"]["d_b"]
        vocab = cfg["task"]["modulus"]
        h1, h2 = cfg["partR"]["hidden"]
        self.embed = nn.Embedding(vocab, d_b)
        self.port = port
        self.fc1 = nn.Linear(d_b, h1)
        self.fc2 = nn.Linear(h1, h2)
        self.fc3 = nn.Linear(h2, vocab)
        self.noise_std = cfg["boundary"]["noise_std"]
        self.cache = {}

    def encode(self, c):
        """z_R(c): port(embed(c)). Boundary noise only in train() mode (solo)."""
        z = self.port(self.embed(c))
        if self.training:
            z = z + self.noise_std * torch.randn_like(z)
        return z

    def body(self, z, capture=False):
        """MLP body fed by a 64-dim boundary vector (composition / zero-glue)."""
        self.cache = {}
        h1 = F.relu(self.fc1(z))
        if capture:
            self.cache["r_hidden"] = h1
        h2 = F.relu(self.fc2(h1))
        return self.fc3(h2)

    def forward(self, c):
        """Solo training forward: g logits from c."""
        return self.body(self.encode(c))


# --------------------------------------------------------------------------- #
# Monolith: E0 transformer at 3 layers, predicting h(a,b).
# --------------------------------------------------------------------------- #
def build_monolith(cfg):
    m = cfg["monolith"]
    return TinyTransformer(
        vocab=cfg["task"]["modulus"], n_classes=cfg["task"]["modulus"],
        d_model=m["d_model"], n_heads=m["n_heads"], n_layers=m["n_layers"],
        mlp_ratio=m["mlp_ratio"], seq_len=m["seq_len"], bottleneck=None)


# --------------------------------------------------------------------------- #
# Arm B' shared autoencoder: one-hot(c)[97] -> 64 (code) -> one-hot(c)[97].
# Two linear layers so the decoder weight matches L's probe (64->97) exactly.
# --------------------------------------------------------------------------- #
class Autoencoder(nn.Module):
    """one-hot(vocab) -> code_dim -> vocab. `hidden=None` is the E1 linear codec
    (enc/dec single Linear, built in the original order so fixed-seed
    reproduction is bit-identical). `hidden=H` makes an MLP codec (A5)."""

    def __init__(self, vocab, code_dim, hidden=None):
        super().__init__()
        if hidden is None:
            self.enc = nn.Linear(vocab, code_dim)
            self.dec = nn.Linear(code_dim, vocab)
        else:
            self.enc = nn.Sequential(nn.Linear(vocab, hidden), nn.ReLU(),
                                     nn.Linear(hidden, code_dim))
            self.dec = nn.Sequential(nn.Linear(code_dim, hidden), nn.ReLU(),
                                     nn.Linear(hidden, vocab))

    def forward(self, onehot):
        return self.dec(self.enc(onehot))


def train_shared_autoencoder(cfg, device, codec=None):
    """Train the shared AE once and return (encoder_codes 97xcode, decoder).

    `codec` (A5) is a dict {hidden, steps, wd}; None reproduces the E1 baseline
    (linear, cfg ae_steps, wd 0.01 == AdamW default).
    """
    vocab = cfg["task"]["modulus"]
    sc = cfg["shared_init"]
    if codec is None:
        codec = {"hidden": None, "steps": sc["ae_steps"], "wd": 0.01}
    torch.manual_seed(sc["ae_seed"])
    ae = Autoencoder(vocab, sc["ae_code_dim"], codec["hidden"]).to(device)
    eye = torch.eye(vocab, device=device)
    target = torch.arange(vocab, device=device)
    opt = torch.optim.AdamW(ae.parameters(), lr=sc["ae_lr"], weight_decay=codec["wd"])
    ae.train()
    for _ in range(codec["steps"]):
        opt.zero_grad()
        loss = F.cross_entropy(ae(eye), target)
        loss.backward()
        opt.step()
    ae.eval()
    with torch.no_grad():
        codes = ae.enc(eye)                    # vocab x code_dim, one code per class
    return codes.detach(), ae.dec


def apply_shared_init(part_l, part_r, codes, decoder):
    """B'/C' init: R's table <- AE encoder codes; L's probe <- AE decoder, frozen.

    Linear decoder: copy weights into L's existing Linear probe (preserves E1's
    RNG path -> bit-identical reproduction). MLP decoder (A5): install the frozen
    decoder stack as L's probe.
    """
    with torch.no_grad():
        part_r.embed.weight.copy_(codes)
    if isinstance(decoder, nn.Linear) and isinstance(part_l.probe, nn.Linear) \
            and decoder.weight.shape == part_l.probe.weight.shape:
        with torch.no_grad():
            part_l.probe.weight.copy_(decoder.weight)
            part_l.probe.bias.copy_(decoder.bias)
    else:
        part_l.probe = decoder
    for p in part_l.probe.parameters():
        p.requires_grad_(False)
