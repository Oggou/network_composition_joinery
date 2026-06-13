"""Minimal training loop for the E0 models.

Recipe (pre-registered): AdamW, lr 1e-3, weight decay 1.0, train to >=99% train
accuracy or max_steps, whichever first. Full-batch gradient descent
(documented decision: batch size unspecified in the spec; full-batch matches the
grokking setup and removes a hyperparameter). Per-run wall-clock guard: if a run
exceeds time_limit_min, stop and report instead of continuing silently.
"""

import time

import numpy as np
import torch

from models import TinyTransformer, MLPModel


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transformer(cfg, seed, with_bottleneck):
    set_seed(seed)
    t = cfg["transformer"]
    bottleneck = None
    if with_bottleneck:
        bc = cfg["bottleneck"]
        bottleneck = {
            "after_block": bc["interface_after_block"],
            "dim": bc["dim"],
            "momentum": bc["momentum"],
            "eps": bc["eps"],
            "seed": seed,   # induced-seam projection seeded from the config seed
        }
    return TinyTransformer(
        vocab=cfg["task"]["modulus"], n_classes=cfg["task"]["modulus"],
        d_model=t["d_model"], n_heads=t["n_heads"], n_layers=t["n_layers"],
        mlp_ratio=t["mlp_ratio"], seq_len=t["seq_len"], bottleneck=bottleneck)


def build_mlp(cfg, seed):
    set_seed(seed)
    m = cfg["mlp"]
    return MLPModel(vocab=cfg["task"]["modulus"], n_classes=cfg["task"]["modulus"],
                    n_layers=m["n_layers"], width=m["width"])


def train_model(model, train_x, train_y, cfg, device):
    """Full-batch train. Returns dict with final acc, steps, stop reason."""
    tc = cfg["train"]
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=tc["lr"],
                            weight_decay=tc["weight_decay"])
    x = train_x.to(device)
    y = train_y.to(device)
    deadline = time.time() + tc["time_limit_min"] * 60
    reason, acc, step = "max_steps", 0.0, 0
    for step in range(1, tc["max_steps"] + 1):
        opt.zero_grad()
        logits = model(x)
        loss = torch.nn.functional.cross_entropy(logits, y)
        loss.backward()
        opt.step()
        with torch.no_grad():
            acc = (logits.argmax(1) == y).float().mean().item()
        if acc >= tc["target_train_acc"]:
            reason = "target_acc"
            break
        if time.time() > deadline:
            reason = "time_limit"
            break
    return {"train_acc": acc, "steps": step, "stop_reason": reason,
            "loss": float(loss.item())}
