"""Model registry rules and resource profiles."""
import struct

import pytest

from phragmosis.core.db import Database
from phragmosis.training.hardware import GpuInfo, HardwareInfo
from phragmosis.training.profiles import PROFILES, plan
from phragmosis.training.registry import HCE_NAME, ModelRegistry, RegistryError, read_pnn_header


def fake_pnn(path, hidden=32, payload=b"\x01\x02\x03"):
    """A file with a valid network header (the registry only inspects the header)."""
    head = b"PHRN" + struct.pack("<6I", 1, 768, hidden, 255, 64, 400) + b"test".ljust(64, b"\0")
    path.write_bytes(head + payload)
    return path


@pytest.fixture
def registry(tmp_path, monkeypatch):
    monkeypatch.setenv("PHRAGMOSIS_HOME", str(tmp_path / "home"))
    return ModelRegistry(Database(tmp_path / "test.db"), store=tmp_path / "store")


def test_hce_is_initial_champion(registry):
    champ = registry.champion()
    assert champ["name"] == HCE_NAME and champ["path"] is None
    assert registry.eval_file_option() == "<hce>"


def test_header_validation(tmp_path):
    bad = tmp_path / "bad.pnn"
    bad.write_bytes(b"XXXX" + bytes(100))
    with pytest.raises(ValueError):
        read_pnn_header(bad)
    assert read_pnn_header(fake_pnn(tmp_path / "ok.pnn", hidden=64))["hidden"] == 64


def test_register_is_content_addressed(registry, tmp_path):
    a = registry.register(fake_pnn(tmp_path / "a.pnn"), "a")
    again = registry.register(fake_pnn(tmp_path / "a2.pnn"), "a-copy")  # same bytes
    assert a == again
    row = registry.get(a)
    assert row["status"] == "candidate" and row["hidden"] == 32
    assert registry.verify(a)


def test_promotion_requires_confirmation_and_validation(registry, tmp_path):
    hce = registry.champion()["id"]
    cid = registry.register(fake_pnn(tmp_path / "c.pnn"), "c")
    with pytest.raises(RegistryError):
        registry.promote(cid, user_confirmed=False)
    with pytest.raises(RegistryError):  # not validated
        registry.promote(cid, user_confirmed=True)
    registry.record_validation_outcome(cid, "inconclusive", {})
    with pytest.raises(RegistryError):
        registry.promote(cid, user_confirmed=True)
    assert registry.champion()["id"] == hce  # nothing changed

    registry.record_validation_outcome(cid, "H1", {"elo": 12.0})
    assert registry.get(cid)["status"] == "approved"
    registry.promote(cid, user_confirmed=True)
    assert registry.champion()["id"] == cid
    assert registry.get(hce)["status"] == "archived"
    assert registry.eval_file_option() == registry.get(cid)["path"]


def test_rejected_candidate_needs_explicit_override(registry, tmp_path):
    cid = registry.register(fake_pnn(tmp_path / "r.pnn"), "r")
    registry.record_validation_outcome(cid, "H0", {})
    assert registry.get(cid)["status"] == "rejected"
    with pytest.raises(RegistryError):
        registry.promote(cid, user_confirmed=True)
    registry.promote(cid, user_confirmed=True, override_validation=True)
    assert registry.champion()["id"] == cid
    ev = [e["event"] for e in registry.events(cid)]
    assert "promoted" in ev and "validated" in ev


def test_rollback(registry, tmp_path):
    hce = registry.champion()["id"]
    with pytest.raises(RegistryError):  # nothing to roll back to
        registry.rollback(user_confirmed=True)
    a = registry.register(fake_pnn(tmp_path / "a.pnn", payload=b"a"), "a")
    b = registry.register(fake_pnn(tmp_path / "b.pnn", payload=b"b"), "b")
    for n in (a, b):
        registry.record_validation_outcome(n, "H1", {})
    registry.promote(a, user_confirmed=True)
    registry.promote(b, user_confirmed=True)
    with pytest.raises(RegistryError):
        registry.rollback(user_confirmed=False)
    assert registry.rollback(user_confirmed=True) == a
    assert registry.champion()["id"] == a
    assert registry.rollback(user_confirmed=True) == hce
    assert registry.champion()["path"] is None


def test_tampered_network_cannot_be_promoted(registry, tmp_path):
    cid = registry.register(fake_pnn(tmp_path / "t.pnn"), "t")
    registry.record_validation_outcome(cid, "H1", {})
    path = registry.get(cid)["path"]
    with open(path, "ab") as f:
        f.write(b"tampered")
    assert not registry.verify(cid)
    with pytest.raises(RegistryError):
        registry.promote(cid, user_confirmed=True)


def _hw(cores=8, gpu=False):
    hw = HardwareInfo(cpu_model="test", physical_cores=cores // 2, logical_cores=cores,
                      memory_total_mb=16000, memory_available_mb=12000)
    if gpu:
        hw.gpus.append(GpuInfo(0, "test gpu", "amd", "rocm", 8192, True))
        hw.torch_device, hw.torch_backend = "cuda:0", "rocm"
    return hw


def test_profiles_scale_threads_and_memory():
    hw = _hw(8)
    b, p, m = (plan(hw, k) for k in ("balanced", "performance", "maximum"))
    assert (b.datagen_threads, p.datagen_threads, m.datagen_threads) == (4, 6, 8)
    assert b.memory_budget_mb < p.memory_budget_mb < m.memory_budget_mb <= hw.memory_available_mb
    assert all(x.trainer_backend == "cpp" for x in (b, p, m))
    assert plan(_hw(1), "balanced").datagen_threads == 1
    assert set(PROFILES) == {"balanced", "performance", "maximum"}


def test_gpu_plan_uses_torch_and_falls_back_to_cpu():
    g = plan(_hw(8, gpu=True), "maximum")
    assert g.trainer_backend == "torch" and g.torch_device == "cuda:0" and g.torch_backend == "rocm"
    assert "ROCM" in " ".join(g.describe())
    c = plan(_hw(8, gpu=True), "maximum", prefer_gpu=False)
    assert c.trainer_backend == "cpp" and c.torch_device == "cpu"
