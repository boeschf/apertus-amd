"""CPU checks for the exact-shape saved CE statistics benchmark."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tomllib
from types import SimpleNamespace

import pytest

from apertus_amd.config import phases, resolve
from apertus_amd.runtime import training_command
from apertus_amd.runs import edf


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "experiments/chonk-lm-head-ce-stats-benchmark-primus268"
VALIDATOR = ROOT / "experiments/validation/chonk_lm_head_ce_stats_benchmark.py"
V = runpy.run_path(str(VALIDATOR))


def test_summarize_keeps_all_pairs_and_separates_event_from_wall_time():
    stock, stats = V["STOCK"], V["STATS"]
    samples = [dict(pair=pair, arm=arm, event_ms=12 if arm == stock else 10,
                    wall_ms=15 if arm == stock else 12)
               for pair in range(V["PAIRS"]) for arm in V["pair_order"](pair)]
    assert V["pair_order"](1) == (stats, stock)
    result = V["summarize"](samples)
    assert result["event_ms"]["paired_speedup"] == 1.2
    assert result["wall_ms"]["paired_speedup"] == 1.25
    assert result["wall_ms"]["candidate_faster_pairs"] == V["PAIRS"]
    with pytest.raises(ValueError, match="missing or reordered"):
        V["summarize"](samples[:-1])
    samples[0]["event_ms"] = float("nan")
    with pytest.raises(ValueError, match="invalid event_ms"):
        V["summarize"](samples)


@pytest.mark.parametrize("fault", [None, "tuning", "read", "solution"])
def test_load_only_requires_exact_training_gemm_entries(monkeypatch, fault):
    monkeypatch.setenv("PYTORCH_TUNABLEOP_FILENAME", "/frozen/rank-0-%d.csv")
    entries = [(*key, val, 1.0) for key, val in V["TUNED_GEMMS"].items()]
    if fault == "solution":
        entries[0] = (*entries[0][:2], "wrong", 1.0)
    tunable = SimpleNamespace(
        is_enabled=lambda: True,
        tuning_is_enabled=lambda: fault == "tuning",
        read_file=lambda filename: filename == "/frozen/rank-0-0.csv" and fault != "read",
        get_results=lambda: tuple(entries),
    )
    torch = SimpleNamespace(cuda=SimpleNamespace(tunable=tunable))
    if fault:
        with pytest.raises(ValueError):
            V["configure_tuning"](torch)
    else:
        assert len(V["configure_tuning"](torch)) == 4


def test_probe_runner_abi_mount_and_output_paths(tmp_path):
    value = resolve(RECIPE, site=ROOT / "config.toml", job_id="123", gpus_per_node=1)
    output = Path("/apertus/output")
    phase, = phases(value, output)
    assert training_command(value, Path(phase["output"]), Path("/scratch/source"),
                            phase["extra_args"])[2:] == [
        "train", str(output), "/scratch/source", value["entrypoint"],
    ]
    value["source_snapshot"] = {"directory": str(tmp_path / "snapshot")}
    mounts = tomllib.loads(edf(value, tmp_path))["mounts"]
    assert mounts[0] == f"{tmp_path}:/apertus"  # Rank zero writes result.json atomically here.
    assert f"{tmp_path}/snapshot:/apertus/source:ro" in mounts
    assert f"{tmp_path}/validation.py:/apertus/validation.py:ro" in mounts


def test_runner_check_cli_validates_retained_samples(tmp_path):
    output = tmp_path / "output"
    output.mkdir()
    (tmp_path / "resolved.json").write_text(json.dumps({
        "source": {"commit": V["COMMIT"]}, "launch": {"job_id": "123"},
    }))
    (output / "rank-0.json").write_text(json.dumps({
        "gpu": "AMD Instinct MI300A", "rank": 0, "target": "gfx942:sramecc+:xnack-",
    }))
    samples = [dict(pair=pair, arm=arm, event_ms=10.0, wall_ms=11.0)
               for pair in range(V["PAIRS"]) for arm in V["pair_order"](pair)]
    report = dict(status="passed", commit=V["COMMIT"], shape=V["SHAPE"], token_chunk=V["CHUNK"],
                  job_id="123", step_id="1", arch="gfx942:sramecc+:xnack-",
                  projection_replay_bitwise=True, within_stats_memory_allowance=True,
                  peak_delta_change_bytes=0, stats_bytes=V["STATS_BYTES"],
                  compiled_graphs={"after_priming": 8, "after_measurement": 8}, verified_imports=5,
                  timing=V["summarize"](samples), samples=samples)
    path = output / "ce-stats-benchmark.json"
    path.write_text(json.dumps(report))
    command = [sys.executable, str(VALIDATOR), "check", str(tmp_path)]
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    subprocess.run(command, env=env, check=True)
    checks = json.loads((output / "checks.json").read_text())
    assert checks["status"] == "passed" and checks["samples"] == len(samples)
    report["samples"].pop()
    path.write_text(json.dumps(report))
    failure = subprocess.run(command, env=env, capture_output=True, text=True)
    assert failure.returncode != 0 and "missing or reordered" in failure.stderr
