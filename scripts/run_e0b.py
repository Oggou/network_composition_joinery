"""E0-b: probe the port-constrained transformer (the induced-seam model).

Same recipe as E0-a's transformer, but with the frozen whitened 64-dim
bottleneck inserted at the layer-2/layer-3 interface. Reuses the shared runner.

Run from the repo root:
    python scripts/run_e0b.py
"""

import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "scripts"))

from run_e0a import run_experiment

if __name__ == "__main__":
    cfg_path = os.path.join(REPO, "configs", "e0_default.yaml")
    run_experiment(["transformer"], with_bottleneck=True,
                   cfg_path=cfg_path, label="e0b")
