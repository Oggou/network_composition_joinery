"""Natural and random-null partition generators.

Decision (confirmed): per-partition dedicated capture. Each natural partition
defines its own unit space = the ordered concatenation of one or more captured
blocks (its "union"), and its own covariance is computed over exactly those
units. A partition is described as:

    {kind, blocks, n1, n2}

where `blocks` are the captured-activation names whose columns are concatenated
(in order) to form the union, and the first n1 columns are B1, the next n2 are
B2 (n1 + n2 == total width of the union).

Random null: for the SAME union, draw a seeded uniform permutation of all
columns and split it at n1, giving identical block sizes. 20 per natural
partition by default.
"""

import numpy as np


def transformer_partitions(n_layers, d_model, d_mlp):
    """Natural partitions for the transformer.

    - layer-boundary cuts: union = residual outputs of all layers; the cut
      between layer c and c+1 puts layers 0..c in B1 and the rest in B2.
    - attention-heads-vs-MLP within each block: union = [attn_b, mlp_b].
    - contiguous neuron halves within each MLP layer: union = [mlp_b].
    """
    parts = []
    resid = [f"resid_{i}" for i in range(n_layers)]
    for c in range(n_layers - 1):
        n1 = (c + 1) * d_model
        n2 = (n_layers - (c + 1)) * d_model
        parts.append({"kind": f"layer_cut_{c}_{c+1}", "blocks": resid, "n1": n1, "n2": n2})
    for b in range(n_layers):
        parts.append({"kind": f"heads_vs_mlp_b{b}",
                      "blocks": [f"attn_{b}", f"mlp_{b}"], "n1": d_model, "n2": d_mlp})
    for b in range(n_layers):
        half = d_mlp // 2
        parts.append({"kind": f"mlp_halves_b{b}",
                      "blocks": [f"mlp_{b}"], "n1": half, "n2": d_mlp - half})
    return parts


def mlp_partitions(n_layers, width):
    """Natural partitions for the MLP (no attention, so no heads-vs-MLP)."""
    parts = []
    hidden = [f"hidden_{i}" for i in range(n_layers)]
    for c in range(n_layers - 1):
        n1 = (c + 1) * width
        n2 = (n_layers - (c + 1)) * width
        parts.append({"kind": f"layer_cut_{c}_{c+1}", "blocks": hidden, "n1": n1, "n2": n2})
    for b in range(n_layers):
        half = width // 2
        parts.append({"kind": f"mlp_halves_b{b}",
                      "blocks": [f"hidden_{b}"], "n1": half, "n2": width - half})
    return parts


def random_perms(part, n_random, seed):
    """Return n_random column permutations (length n1+n2) for a partition."""
    total = part["n1"] + part["n2"]
    rng = np.random.default_rng(seed)
    return [rng.permutation(total) for _ in range(n_random)]
