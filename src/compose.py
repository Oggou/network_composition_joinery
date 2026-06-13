"""Glue definitions, the calibration loop, zero-glue plug, and the composed
model used for the seam-SQS probe.

Composition is z_L -> glue -> R.body. Parts are frozen; only the glue trains, on
the calibration set (K pairs from the train half, labeled h). Zero-glue plugs
z_L straight into R.body (glue = identity/absent).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def make_glue(arm, d_b):
    """Arm A: MLP d_b->2*d_b->d_b, GELU. Others: linear d_b->d_b init identity."""
    if arm == "A":
        return nn.Sequential(nn.Linear(d_b, 2 * d_b), nn.GELU(), nn.Linear(2 * d_b, d_b))
    lin = nn.Linear(d_b, d_b)
    with torch.no_grad():
        lin.weight.copy_(torch.eye(d_b))
        lin.bias.zero_()
    return lin


def count_trainable(module):
    return sum(p.numel() for p in module.parameters() if p.requires_grad)


@torch.no_grad()
def composed_accuracy(part_l, part_r, glue, x, y_h, device):
    """Composed accuracy on (x, y_h). glue=None means zero-glue (identity)."""
    part_l.eval(); part_r.eval()
    z = part_l.boundary(x.to(device))
    if glue is not None:
        glue.eval()
        z = glue(z)
    logits = part_r.body(z)
    return (logits.argmax(1) == y_h.to(device)).float().mean().item()


def calibrate(part_l, part_r, glue, calib_x, calib_h, eval_x, eval_h, cfg, device, seed):
    """Train glue on the calibration set; track composed eval accuracy.

    Returns dict: with_glue_acc (final), acc_trace [(step, acc)],
    steps_to_95, glue_params.
    """
    cc = cfg["calibration"]
    for p in part_l.parameters():
        p.requires_grad_(False)
    for p in part_r.parameters():
        p.requires_grad_(False)
    part_l.eval(); part_r.eval()
    glue.to(device).train()
    opt = torch.optim.AdamW(glue.parameters(), lr=cc["lr"])
    gen = torch.Generator(device="cpu").manual_seed(seed)

    cx, ch = calib_x.to(device), calib_h.to(device)
    n = cx.shape[0]
    with torch.no_grad():
        zL_all = part_l.boundary(cx)          # parts frozen -> precompute boundary

    trace = []
    for step in range(1, cc["steps"] + 1):
        idx = torch.randint(0, n, (cc["batch"],), generator=gen)
        opt.zero_grad()
        logits = part_r.body(glue(zL_all[idx]))
        loss = F.cross_entropy(logits, ch[idx])
        loss.backward()
        opt.step()
        if step % cc["eval_every"] == 0 or step == cc["steps"]:
            acc = composed_accuracy(part_l, part_r, glue, eval_x, eval_h, device)
            trace.append((step, acc))
            glue.train()

    final = trace[-1][1]
    target = 0.95 * final
    steps_to_95 = next((s for s, a in trace if a >= target), trace[-1][0])
    return {"with_glue_acc": final, "acc_trace": trace,
            "steps_to_95": steps_to_95, "glue_params": count_trainable(glue)}


@torch.no_grad()
def stats_correction_accuracy(part_l, part_r, calib_x, c_all, eval_x, eval_h,
                              device, eps=1e-8):
    """Part 2b: parameter-free REPAIR-style correction. Per-dimension affine that
    matches z_L's mean/std (over the calibration set) to R's expected input
    mean/std (z_R over all c). Returns corrected zero-glue eval accuracy."""
    part_l.eval(); part_r.eval()
    z_l_cal = part_l.boundary(calib_x.to(device))
    mu_l, sd_l = z_l_cal.mean(0), z_l_cal.std(0)
    z_r = part_r.encode(c_all.to(device))               # R's expected input
    mu_r, sd_r = z_r.mean(0), z_r.std(0)
    z_l_eval = part_l.boundary(eval_x.to(device))
    corrected = (z_l_eval - mu_l) / (sd_l + eps) * sd_r + mu_r
    logits = part_r.body(corrected)
    return (logits.argmax(1) == eval_h.to(device)).float().mean().item()


class ComposedModel(nn.Module):
    """L -> glue -> R.body, exposing z_L and R's first hidden for the seam SQS.

    On capture=True, z_L is detached to a leaf requiring grad so the probe can
    take per-example gradients of the loss w.r.t. the boundary activations even
    though all parts/glue are frozen.
    """

    def __init__(self, part_l, part_r, glue):
        super().__init__()
        self.part_l = part_l
        self.part_r = part_r
        self.glue = glue
        self.cache = {}

    def forward(self, x, capture=False):
        self.cache = {}
        z = self.part_l.boundary(x)            # eval mode -> no noise
        if capture:
            z = z.detach().requires_grad_(True)
        logits = self.part_r.body(self.glue(z), capture=True)
        if capture:
            self.cache["z_L"] = z
            self.cache["r_hidden"] = self.part_r.cache["r_hidden"]
        return logits
