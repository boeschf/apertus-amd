"""CPU child/timeout tests; no processes, scheduler, vendor modules or GPU access."""
import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "experiments/validation/chonk_grouped_forward_performance.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    return module


def test_direct_timeout_escalation_reaps_within_reserved_budget(monkeypatch):
    p = load("grouped_timeout_fixture", SCRIPT); order = []
    monkeypatch.setattr(p, "time", SimpleNamespace(monotonic=lambda: 0.))
    primary = p.subprocess.TimeoutExpired("original", 470)
    class Child:
        waits = 0
        def wait(self, timeout):
            order.append(("wait", timeout)); self.waits += 1
            if self.waits == 1: raise primary
            if self.waits == 2: raise p.subprocess.TimeoutExpired("terminating", timeout)
            return -9
        def terminate(self): order.append("terminate")
        def kill(self): order.append("kill")
    with pytest.raises(p.subprocess.TimeoutExpired) as caught: p.wait_worker(Child(), 480)
    assert caught.value is primary
    assert order == [("wait", 470), "terminate", ("wait", 5), "kill", ("wait", 5)]


def test_failed_direct_teardown_does_not_mask_primary(monkeypatch):
    p = load("grouped_teardown_failure_fixture", SCRIPT)
    monkeypatch.setattr(p, "time", SimpleNamespace(monotonic=lambda: 0.))
    primary = KeyboardInterrupt("primary")
    class Child:
        def wait(self, timeout): raise primary
        def terminate(self): raise OSError("stop failed")
    with pytest.raises(KeyboardInterrupt) as caught: p.wait_worker(Child(), 480)
    assert caught.value is primary and any("stop failed" in note for note in primary.__notes__)
