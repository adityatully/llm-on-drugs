"""Both GPU guards, with a fake /proc, nvidia-smi and CUDA."""
import os, subprocess, sys
from pathlib import Path

import pytest, torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import sober_check as guard

MISMATCH = "Failed to initialize NVML: Driver/library version mismatch"


@pytest.fixture(autouse=True)
def fake(tmp_path, monkeypatch):
    monkeypatch.setattr(guard, "PROC", tmp_path)
    monkeypatch.setattr(guard, "baseline", None)
    monkeypatch.setattr(guard.time, "sleep", lambda s: None)
    monkeypatch.setattr(guard.os, "_exit", sys.exit)
    monkeypatch.setattr(guard.subprocess, "run", lambda *a, **k: pytest.fail("unexpected nvidia-smi"))
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: pytest.fail("unexpected CUDA"))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 0)


def process(pid, name, device, parent=0, group=None):
    p = guard.PROC / str(pid)
    (p / "fd").mkdir(parents=True)
    (p / "comm").write_text(name + "\n")
    (p / "status").write_text(f"Tgid:\t{group or pid}\nPPid:\t{parent}\n")
    (p / "fd" / "1").touch()  # a vanished link must not hide the next holder
    (p / "fd" / "2").symlink_to("/dev/" + device)


def test_holders(monkeypatch):
    monkeypatch.setattr(guard.os, "getpid", lambda: 100)
    process(100, "me", "nvidia0")
    process(101, "thread", "nvidiactl", group=100)
    process(102, "child", "nvidia0", parent=100)
    process(103, "grandchild", "nvidia-uvm", parent=102)
    process(104, "Xorg", "nvidiactl")
    process(105, "gnome-shell", "nvidia0")
    process(106, "worker", "nvidia1")
    process(107, "worker", "nvidia0")
    process(108, "worker", "nvidiactl")
    process(109, "worker", "nvidia-uvm")
    (guard.PROC / "110").mkdir()
    assert guard.holders() == {107, 108, 109}
    monkeypatch.setattr(guard, "smi", lambda q: ["100", "101", "102", "103", "107"])
    assert guard.other_pids() == ["107"]


def mismatch(monkeypatch, used=250, stdout=False):
    def fail(*a, **k):
        raise subprocess.CalledProcessError(1, "nvidia-smi", output=MISMATCH if stdout else "", stderr="" if stdout else MISMATCH)
    monkeypatch.setattr(guard.subprocess, "run", fail)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (0, used * guard.MIB))


def leaves(monkeypatch, sleeps):
    waits = []
    def sleep(s):
        waits.append(s)
        if len(waits) > sleeps: pytest.fail("guard stayed too long")
    monkeypatch.setattr(guard.time, "sleep", sleep)
    with pytest.raises(SystemExit) as e: guard.yield_to_others()
    assert e.value.code == 3 and waits == [0.25] * sleeps


def test_smi_first(monkeypatch):
    monkeypatch.setattr(guard, "smi", lambda q: ["200"] if q.startswith("gpu") else [])
    guard.require_empty_gpu()
    for memory, pids in [(201, []), (0, ["123456789"])]:
        monkeypatch.setattr(guard, "smi", lambda q: [str(memory)] if q.startswith("gpu") else pids)
        with pytest.raises(SystemExit): guard.require_empty_gpu()
    leaves(monkeypatch, 0)


@pytest.mark.parametrize("error", [subprocess.CalledProcessError(1, "smi", stderr="permission denied"), FileNotFoundError()])
def test_other_smi_failure(monkeypatch, error):
    def fail(q): raise error
    monkeypatch.setattr(guard, "smi", fail)
    with pytest.raises(type(error)): guard.require_empty_gpu()
    leaves(monkeypatch, 0)


def test_fallback_start_and_holder(monkeypatch):
    mismatch(monkeypatch, 601)
    with pytest.raises(SystemExit): guard.require_empty_gpu()
    mismatch(monkeypatch, 600, stdout=True)
    guard.require_empty_gpu()
    assert guard.baseline == 600
    process(123456789, "other", "nvidiactl")
    leaves(monkeypatch, 0)
    with pytest.raises(SystemExit): guard.require_empty_gpu()


def test_memory_subtracts_baseline_and_reserved_and_resets(monkeypatch):
    mismatch(monkeypatch)
    guard.require_empty_gpu()
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda: 16000 * guard.MIB)
    readings = iter([1001, 1000, 1001, 1001])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda: (500 * guard.MIB, (16750 + next(readings)) * guard.MIB))
    leaves(monkeypatch, 3)
    assert not list(readings)


def test_cuda_failure(monkeypatch):
    mismatch(monkeypatch)
    guard.require_empty_gpu()
    def fail(): raise RuntimeError("CUDA")
    monkeypatch.setattr(torch.cuda, "mem_get_info", fail)
    leaves(monkeypatch, 0)
    with pytest.raises(RuntimeError): guard.require_empty_gpu()
