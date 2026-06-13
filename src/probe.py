"""Covariance capture + Seam Quality Score (SQS).

Math (pre-registered, do not modify):
  Activation covariance: A (examples x units), center, C = A^T A / (N-1).
  Gradient covariance:   same, with per-example gradients of the loss w.r.t.
                         the captured activations.
  within(B)     = EffRank(C[B,B])
  cross(B1,B2)  = EffRank(C[B1,B2])   (rectangular -> singular values directly)
  SQS(P)        = 1 - cross(B1,B2) / min(within(B1), within(B2)),  clamped [-1,1]
"""

import numpy as np
import torch

from effrank import effective_rank


def _last_pos(t):
    """Captured tensor -> (N, units) numpy. Take final sequence position if 3-D."""
    if t.dim() == 3:
        t = t[:, -1, :]
    return t.detach().to(torch.float64).cpu().numpy()


def capture_covariance_data(model, eval_x, eval_y, microbatch, device):
    """Run the fixed eval batch through `model` in microbatches and collect,
    per captured block, both the activation matrix and the per-example gradient
    matrix (loss gradient w.r.t. that activation).

    Returns (acts, grads): dicts name -> (N, units) numpy arrays.
    """
    model.eval()
    n = eval_x.shape[0]
    acts, grads = {}, {}
    for start in range(0, n, microbatch):
        xb = eval_x[start:start + microbatch].to(device)
        yb = eval_y[start:start + microbatch].to(device)
        logits = model(xb, capture=True)
        names = list(model.cache.keys())
        tensors = [model.cache[name] for name in names]
        loss = torch.nn.functional.cross_entropy(logits, yb, reduction="sum")
        gout = torch.autograd.grad(loss, tensors)
        for name, a, g in zip(names, tensors, gout):
            acts.setdefault(name, []).append(_last_pos(a))
            grads.setdefault(name, []).append(_last_pos(g))
    acts = {k: np.concatenate(v, axis=0) for k, v in acts.items()}
    grads = {k: np.concatenate(v, axis=0) for k, v in grads.items()}
    return acts, grads


def union_covariance(data, blocks):
    """Centered covariance C = A^T A / (N-1) over the concatenated `blocks`."""
    a = np.concatenate([data[b] for b in blocks], axis=1)
    a = a - a.mean(axis=0, keepdims=True)
    n = a.shape[0]
    return (a.T @ a) / (n - 1)


def sqs_from_cov(cov, idx1, idx2):
    """SQS for a covariance matrix `cov` split into index sets idx1, idx2."""
    idx1 = np.asarray(idx1)
    idx2 = np.asarray(idx2)
    within1 = effective_rank(cov[np.ix_(idx1, idx1)])
    within2 = effective_rank(cov[np.ix_(idx2, idx2)])
    cross = effective_rank(cov[np.ix_(idx1, idx2)])
    denom = min(within1, within2)
    raw = 1.0 - cross / denom if denom > 0 else 0.0
    sqs = max(-1.0, min(1.0, raw))
    return {"within1": within1, "within2": within2, "cross": cross, "SQS": sqs}


def evaluate_partition(cov, part, perm=None):
    """SQS for one natural (perm=None) or random (perm given) split of a union."""
    n1 = part["n1"]
    total = part["n1"] + part["n2"]
    order = np.arange(total) if perm is None else np.asarray(perm)
    return sqs_from_cov(cov, order[:n1], order[n1:total])
