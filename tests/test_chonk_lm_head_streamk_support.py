"""CPU contracts for the exact-shape hipBLASLt support receipt."""

import json
from pathlib import Path
import runpy
import tomllib

import pytest

from apertus_amd import runs
from apertus_amd.cli import plan


ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = ROOT / "experiments/chonk-lm-head-streamk-support-primus268"
parse_query = runpy.run_path(ROOT / "experiments/validation/chonk_lm_head_streamk_support.py")["parse_query"]
BUDGET = 80 * 1024**2
LIBRARY = "LT_QUERY library 100401 39d8d603\n"


def query(algorithm, status=0, workspace=4096, mode=None):
    if mode is None:
        mode = {76348: 0, 84216: 3}[algorithm]
    return (
        f"LT_QUERY lookup {algorithm} 0 1 3\n"
        f"LT_QUERY support {algorithm} {status} {workspace}\n"
        f"LT_QUERY kernel {algorithm} Cijk_Ailk_Bljk_BBS_BH_MT256x128x64_ISA942_SK{mode}_WS64\n"
    )


@pytest.mark.parametrize("candidate,outcome,accepted,workspace", [
    (query(84216), "accepted", True, 4096),
    (query(84216, status=3), "rejected", False, None),
    ("LT_QUERY lookup 84216 3 0 3\n", "unlisted", False, None),
    ("LT_QUERY lookup 84216 0 0 3\n", "unlisted", False, None),
    ("LT_QUERY lookup 84216 6 0 3\n", "lookup_failed", False, None),
    (query(84216, workspace=BUDGET), "over_budget", True, BUDGET),
    (query(84216, workspace=BUDGET + 1), "over_budget", True, BUDGET + 1),
])
def test_candidate_outcomes(candidate, outcome, accepted, workspace):
    report = parse_query(LIBRARY + query(76348) + candidate, BUDGET)
    result = report["solutions"][84216]
    assert report["baseline_confirmed"] and report["outcome"] == outcome
    assert result["accepted"] == accepted
    assert result["within_torch_budget"] == (outcome == "accepted")
    assert result["required_workspace_bytes"] == workspace


def test_baseline_failure_invalidates_candidate_result():
    report = parse_query(LIBRARY + query(76348, status=3) + query(84216), BUDGET)
    assert not report["baseline_confirmed"]
    assert report["outcome"] == "invalid_baseline"
    assert report["solutions"][84216]["support_status"] == 0


@pytest.mark.parametrize("candidate", [
    query(84216, mode=0),
    "LT_QUERY lookup 84216 0 1 3\n",
    "LT_QUERY lookup 84216 3 0 3\n" + query(84216),
    query(84216, workspace=-1),
    query(84216).replace("ISA942", "ISA950"),
])
def test_fail_closed_on_incomplete_or_wrong_kernel_receipt(candidate):
    with pytest.raises(ValueError):
        parse_query(LIBRARY + query(76348) + candidate, BUDGET)


def test_prepare_only_freezes_existing_allocation_without_scheduler(tmp_path, monkeypatch):
    resolved = plan(EXPERIMENT, site=ROOT / "config.toml", job_id="807222", data_root=tmp_path,
                    gpus_per_node=1, cpus_per_task=4, memory_gb=8, time="00:03:00")
    monkeypatch.setattr(runs, "image_manifest", lambda *a: None)
    monkeypatch.setattr(runs, "launch", lambda *a: pytest.fail("unexpected launch"))
    monkeypatch.setattr(runs.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    directory = runs.run(resolved, prepare_only=True)
    frozen = json.loads((directory / "resolved.json").read_text())
    assert json.loads((directory / "launch.json").read_text()) == {
        "status": "prepared", "job_id": "807222", "submit": False,
    }
    assert not (directory / "job.sh").exists() and not (directory / "result.json").exists()
    assert runs.sha256(directory / "validation.py") == frozen["validation"]["sha256"]
    assert frozen["tooling"]["apertus_amd/runtime.py"] == runs.sha256(directory / "tooling/apertus_amd/runtime.py")
    assert f"{directory}/validation.py:/apertus/validation.py:ro" in tomllib.loads(
        (directory / "container.toml").read_text())["mounts"]
