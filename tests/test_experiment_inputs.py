"""CPU checks for explicit launch settings, GEMM inputs, and historical cache identity."""

from copy import deepcopy
from pathlib import Path
import tomllib

import pytest

from apertus_amd import cache, experiment_inputs, runtime, runs
from apertus_amd.config import resolve


ROOT = Path(__file__).resolve().parents[1]
SITE = ROOT / "config.toml"
TUNED = ROOT / "experiments/chonk-vpp2-pp3-calls-rocprof-m0aa4b4f0546b-i910bfcf936d3"
WARM = "c8c6a9da570a0897de638e795da0a4f8bf82fd5a48939b4134a6c30c27562362"


def tuned():
    return resolve(TUNED, site=SITE, submit=True, time="01:45:00", cache_mode="warm", cache_generation=WARM)


def test_tuning_tables_are_frozen_and_rank_private(tmp_path):
    settings = tuned()
    run, output = tmp_path, tmp_path / "output"
    output.mkdir()
    experiment_inputs.freeze(settings, run)
    spec = tomllib.loads(runs.edf(settings, run))
    assert f"{run}/gemm-inputs:/apertus/gemm-inputs:ro" in spec["mounts"]
    first = experiment_inputs.prepare_gemm(settings, run, output, 4, 0)
    second = experiment_inputs.prepare_gemm(settings, run, output, 7, 3)
    for env in (first, second):
        assert env["PYTORCH_TUNABLEOP_ENABLED"] == "1" and env["PYTORCH_TUNABLEOP_TUNING"] == "0"
        assert "TE_HIPBLASLT_ALGO_SAVE" not in env and "TE_HIPBLASLT_TUNING_RUN_COUNT" not in env
    assert first["TE_HIPBLASLT_ALGO_LOAD"] != second["TE_HIPBLASLT_ALGO_LOAD"]
    table = run / "gemm-inputs/tunableop.csv"
    before = table.read_bytes()
    rank0 = Path(first["PYTORCH_TUNABLEOP_FILENAME"].replace("%d", "0"))
    rank3 = Path(second["PYTORCH_TUNABLEOP_FILENAME"].replace("%d", "3"))
    assert rank0.read_bytes() == rank3.read_bytes() == before
    rank0.write_bytes(b"library output")
    assert rank3.read_bytes() == table.read_bytes() == before
    table.write_bytes(b"changed")
    with pytest.raises(ValueError, match="GEMM table checksum mismatch"):
        experiment_inputs.prepare_gemm(settings, run, output, 8, 0)


def test_declared_file_digest_is_checked_again_before_freeze(tmp_path):
    value = tuned()
    source = tmp_path / "tunableop.csv"
    source.write_bytes(b"changed after resolve")
    value["gemm_tuning"]["tunableop"]["path"] = str(source)
    with pytest.raises(ValueError, match="GEMM table checksum mismatch"):
        experiment_inputs.freeze(value, tmp_path)


@pytest.mark.parametrize("key,value", [
    ("NCCL_MAX_NCHANNELS", "32"),
    ("TORCH_NCCL_ENABLE_TIMING", "1"),
    ("PYTORCH_TUNABLEOP_TUNING", "1"),
    ("TE_HIPBLASLT_ALGO_LOAD", "/ambient.csv"),
])
def test_reject_inherited_overrides(key, value):
    settings = tuned()
    assert experiment_inputs.execution_environment(settings, {"NCCL_MAX_NCHANNELS": "16"})["NCCL_MAX_NCHANNELS"] == "16"
    with pytest.raises(ValueError, match=key):
        experiment_inputs.execution_environment(settings, {key: value})


def test_tuned_recipe_supports_managed_settings_in_environment():
    settings = tuned()
    settings["environment"].update(settings.pop("execution_environment"))
    settings.pop("legacy_cache_inputs_sha256")
    declared = experiment_inputs.execution_environment(settings, {"NCCL_MAX_NCHANNELS": "16"})
    assert declared["NCCL_MAX_NCHANNELS"] == "16"
    assert declared["NCCL_RUNTIME_CONNECT"] == "0"
    assert experiment_inputs.identity(settings)["execution_environment"] == declared
    with pytest.raises(ValueError, match="NCCL_MAX_NCHANNELS"):
        experiment_inputs.execution_environment(settings, {"NCCL_MAX_NCHANNELS": "32"})
    settings["environment"]["TORCH_NCCL_DEBUG_INFO_TEMP_FILE"] = "/elsewhere/watchdog-"
    with pytest.raises(ValueError, match="watchdog output"):
        experiment_inputs.resolve(settings, TUNED, settings["environment"])


def test_historical_cache_key_and_generation_do_not_change(tmp_path):
    settings = tuned()
    settings["source_snapshot"] = {"sha256": "a" * 64}
    target = "gfx942:sramecc+:xnack-"
    descriptor = runtime.compiler_cache_descriptor(settings, target)
    original = {k: v for k, v in settings.items()
                if k not in ("legacy_cache_inputs_sha256", "execution_environment", "gemm_tuning")}
    assert descriptor == runtime.compiler_cache_descriptor(original, target)
    assert descriptor["adapter"] == 3
    with pytest.raises(ValueError, match="incomplete cache generation"):
        cache.stage(tmp_path, descriptor, tmp_path / "seed", max_bytes=1024, generation=WARM)
    changed = deepcopy(settings)
    changed["execution_environment"]["NCCL_MAX_NCHANNELS"] = "32"
    with pytest.raises(ValueError, match="adapter-3 execution input pin mismatch"):
        runtime.compiler_cache_descriptor(changed, target)
    changed.pop("legacy_cache_inputs_sha256")
    modern = runtime.compiler_cache_descriptor(changed, target)
    assert modern["adapter"] == 4 and cache.identity(modern) != cache.identity(descriptor)
    changed["gemm_tuning"]["tunableop"]["path"] = "/another/path.csv"
    assert runtime.compiler_cache_descriptor(changed, target) == modern
    changed["gemm_tuning"]["tunableop"]["sha256"] = "b" * 64
    assert runtime.compiler_cache_descriptor(changed, target) != modern
