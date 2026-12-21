# Can two independently trained networks work together?

The left network learns modular multiplication. The right network learns to square a residue. Both can solve their own task and still disagree about what a hidden vector means.

For a concrete example, take `a = 3`, `b = 4` and `p = 97`. The first part should represent 12. The second part should turn that representation into **47**, since 144 modulo 97 is 47. The experiment measures what happens when the two parts exchange hidden vectors.

## Follow the signal across the boundary

- [tasks_e1.py](src/tasks_e1.py) builds the component tasks and held-out input pairs. Calibration pairs come from the training half.
- [ports.py](src/ports.py) changes the representation passed between components. The experiment compares a free interface with constrained versions and a shared initialization control.
- [compose.py](src/compose.py) joins the components, calibrates the connecting map and scores the composed model.
- [align.py](src/align.py) measures representation agreement. [probe.py](src/probe.py) tests candidate partitions.

The [E1 configuration](configs/e1_default.yaml) also specifies a model trained directly on the composed task. This gives a reference for how well the whole task can be learned without splitting it.

## Run the checks

Install PyTorch for your platform, then run the suite from the repository root.

```sh
python -m pip install -r requirements.txt
python -m pytest -q tests
```

The reference check passed all 36 tests. For a short CUDA trial, run `python scripts/run_e1.py --smoke`. It uses the first arm and seed. Omit `--smoke` to compare all arms. Inspect component accuracy before attributing an end-to-end failure to the interface.
