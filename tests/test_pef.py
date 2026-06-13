import pytest
import torch

from pef import save_pef, load_pef, anchor_hash, PEF_VERSION


BOUNDARY = {"d_b": 64, "n_values": 97, "noise_std": 0.1}


def test_roundtrip_bitwise(tmp_path):
    t = torch.randn(97, 64)
    h = anchor_hash(t)
    p = str(tmp_path / "anchor.pef")
    save_pef(p, "anchor_table", t, h, BOUNDARY, "BIG")
    obj = load_pef(p, expected_role="anchor_table", expected_hash=h)
    assert obj["payload"].numpy().tobytes() == t.numpy().tobytes()   # bitwise equal


def test_hash_mismatch_refused(tmp_path):
    t = torch.randn(97, 64)
    p = str(tmp_path / "anchor.pef")
    save_pef(p, "anchor_table", t, anchor_hash(t), BOUNDARY, "BIG")
    with pytest.raises(ValueError):
        load_pef(p, expected_hash="deadbeef")


def test_version_refused(tmp_path):
    p = str(tmp_path / "bad.pef")
    torch.save({"pef_version": "9.9", "role": "anchor_table", "anchor_sha256": "x",
                "boundary": BOUNDARY, "arch_meta": {}, "payload": torch.zeros(1)}, p)
    with pytest.raises(ValueError):
        load_pef(p)


def test_role_mismatch_refused(tmp_path):
    t = torch.randn(4, 4)
    p = str(tmp_path / "a.pef")
    save_pef(p, "anchor_table", t, anchor_hash(t), BOUNDARY, "BIG")
    with pytest.raises(ValueError):
        load_pef(p, expected_role="part_R")


def test_state_dict_payload_roundtrip(tmp_path):
    sd = {"fc.weight": torch.randn(3, 3), "fc.bias": torch.randn(3)}
    h = "abc123"
    p = str(tmp_path / "part.pef")
    save_pef(p, "part_R", sd, h, BOUNDARY, "EDGE")
    obj = load_pef(p, expected_role="part_R", expected_hash=h)
    for k in sd:
        assert torch.equal(obj["payload"][k], sd[k])
    assert obj["pef_version"] == PEF_VERSION
