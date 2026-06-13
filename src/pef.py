"""Port Exchange Format v0 (PEF).

A PEF file is a single torch.save dict carrying the ARTIFACT (never re-derived
on the far side):

  { "pef_version": "0.1",
    "role": "anchor_table" | "part_R" | "part_L",
    "anchor_sha256": <hex of T.float32.cpu.numpy().tobytes()>,
    "boundary": {"d_b": 64, "n_values": 97, "noise_std": 0.1},
    "arch_meta": {"device": str, "torch": str, "platform": str},
    "payload": <T tensor, or a state_dict> }

load_pef REFUSES (raises, no fallback) on version or hash mismatch.
"""

import hashlib
import platform

import torch

PEF_VERSION = "0.1"


def anchor_hash(table):
    """sha256 hex of the anchor table's float32 CPU bytes."""
    t = table.detach().to("cpu").to(torch.float32).contiguous()
    return hashlib.sha256(t.numpy().tobytes()).hexdigest()


def arch_meta(device):
    return {"device": str(device), "torch": torch.__version__,
            "platform": platform.platform()}


def save_pef(path, role, payload, anchor_sha256, boundary, device):
    obj = {
        "pef_version": PEF_VERSION,
        "role": role,
        "anchor_sha256": anchor_sha256,
        "boundary": boundary,
        "arch_meta": arch_meta(device),
        "payload": payload,
    }
    torch.save(obj, path)
    return obj


def load_pef(path, expected_role=None, expected_hash=None):
    obj = torch.load(path, map_location="cpu", weights_only=False)
    if obj.get("pef_version") != PEF_VERSION:
        raise ValueError(f"PEF version mismatch: {obj.get('pef_version')!r} != {PEF_VERSION!r}")
    if expected_role is not None and obj.get("role") != expected_role:
        raise ValueError(f"PEF role mismatch: {obj.get('role')!r} != {expected_role!r}")
    if expected_hash is not None and obj.get("anchor_sha256") != expected_hash:
        raise ValueError("PEF anchor hash mismatch -- refusing to load (no fallback).")
    return obj
