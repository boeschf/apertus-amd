"""CPU checks for the image-local functional checks and RCCL ablation."""

from copy import deepcopy
import hashlib
from pathlib import Path
import runpy

import pytest

from apertus_amd.config import resolve


ROOT = Path(__file__).resolve().parents[1]
VALIDATORS = ROOT / "experiments/validation"
RCCL = runpy.run_path(VALIDATORS / "apertus2_primus268_rccl.py")
COMPONENTS = runpy.run_path(VALIDATORS / "apertus2_primus268_components.py")
ATTENTION = runpy.run_path(VALIDATORS / "apertus2_primus268_attention.py")
HOST = "nid002988"


def native_table():
    parts = ["# rccl-tests version 2.18.3-Unknown  rccl-headers=23007 rccl-library=23004"]
    parts.extend(f"# Rank {i} Group 0 Pid {123+i} on {HOST} device {i} AMD Instinct MI300A" for i in range(4))
    parts.extend(f"{2**n} {2**(n-2)} float sum -1 23.0 0.10 0.15 0 24.0 0.09 0.14 0"
                 for n in range(5, 27))
    parts += ["# Out of bounds values : 0 OK", "# Collective test concluded: all_reduce_perf"]
    return "\n".join(parts) + "\n"


@pytest.mark.parametrize("nodes", [1, 2])
def test_rccl_plan_has_two_matched_repeats_per_setting(nodes):
    p = resolve(ROOT / "experiments/apertus2-primus268-rccl-p2p-ic6430be1510f",
                site=ROOT / "config.toml", submit=True, nodes=nodes,
                nodelist=HOST if nodes == 1 else f"{HOST},nid002994")
    assert len(RCCL["check_matrix"](p)) == nodes
    assert len(p["procedure"]["commands"]) == 18
    bad = deepcopy(p)
    bad["procedure"]["commands"][3][4] = "1"
    with pytest.raises(ValueError, match="matrix"):
        RCCL["check_matrix"](bad)


def test_rccl_parses_all_samples_and_requires_real_rank_placement():
    rows = RCCL["parse_table"](native_table(), "all_reduce_perf", [HOST], route=False)
    assert [r["bytes"] for r in rows] == [2**n for n in range(5, 27)]
    assert rows[-1]["out"] == [23.0, 0.10, 0.15]
    assert rows[-1]["inplace_validated"] is True
    with pytest.raises(ValueError, match="placement"):
        RCCL["parse_table"](native_table(), "all_reduce_perf", ["nid002994"], route=False)


@pytest.mark.parametrize(("before", "after"), [
    ("0 OK", "1 FAILED"), ("rccl-library=23004", "rccl-library=23003"),
    ("24.0 0.09 0.14 0", "24.0 0.09 0.14 N/A"), ("23.0", "nan"),
])
def test_rccl_rejects_bad_numerics_and_wrong_library(before, after):
    with pytest.raises(ValueError):
        RCCL["parse_table"](native_table().replace(before, after), "all_reduce_perf", [HOST], route=False)


def test_component_smokes_require_metadata_beyond_process_exit():
    allowed = COMPONENTS["allocated_hosts"]
    assert allowed("nid[002988,002994]") == (HOST, "nid002994")
    with pytest.raises(ValueError, match="allocation"):
        allowed("nid[002988,002990]")
    with pytest.raises(ValueError, match="GPU AITER"):
        COMPONENTS["native_receipt"]("seed", '{"status":"passed","scope":"metadata only"}', 0)
    with pytest.raises(ValueError, match="lifetime"):
        COMPONENTS["native_receipt"]("lifetime", "PASS rank=0", 0)


def test_tp1_fixture_correction_changes_only_the_call(tmp_path, monkeypatch):
    f = COMPONENTS["corrected_reference"]
    source = tmp_path / "image"
    scratch = tmp_path / "job"
    source.mkdir()
    scratch.mkdir()
    call = COMPONENTS["TP_CALL"]
    raw = b"# optimizer test\n" + call + b"\nassert False\n"
    corrected = raw.replace(call, call[:-1] + b", tp_group=None)")
    helper = b"# numerical attention policy\n"
    (source / "check-stack.py").write_bytes(raw)
    (source / "attention-accuracy.py").write_bytes(helper)
    for key, value in (("BAKED_STACK_SHA256", raw), ("CORRECTED_STACK_SHA256", corrected),
                       ("ATTENTION_HELPER_SHA256", helper)):
        monkeypatch.setitem(f.__globals__, key, hashlib.sha256(value).hexdigest())
    assert f(source, scratch).read_bytes() == corrected
    assert (scratch / "attention-accuracy.py").read_bytes() == helper
    assert (source / "check-stack.py").read_bytes() == raw
    (source / "attention-accuracy.py").write_bytes(b"unexpected")
    with pytest.raises(ValueError, match="reviewed bytes"):
        f(source, scratch)


def test_attention_instrumentation_keeps_original_assertions_and_order():
    anchors = dict(ATTENTION["MARKERS"])
    lines = [
        ATTENTION["ATTENTION_BEGIN"] + "2,128)\n",
        "    actual=flash_attn_func(q)\n",
        "    actual=actual[0]\n",
        "    assert validation_unchanged\n",
        "    gradient=torch.randn_like(actual)\n",
        "    actual.backward(gradient)\n",
        "    expected.backward(gradient.float().cpu())\n",
        "    attention_accuracy={}\n",
    ]
    text = "".join(lines)
    plate = text + ATTENTION["ATTENTION_END"] + "))\n"
    code = ATTENTION["instrument_attention"](plate)
    compile(code, "<fixture>", "exec")
    assert [line for line in code.splitlines(keepends=True)[1:-1]
            if not line.startswith("    mark(")] == text.splitlines(keepends=True)
    assert [line.strip() for line in code.splitlines() if line.strip().startswith("mark(")] == [
        f"mark({stage!r})" for stage in anchors.values()]
    with pytest.raises(ValueError, match="phase anchor"):
        ATTENTION["instrument_attention"](plate.replace("actual.backward", "wrong.backward"))


def test_isolated_attention_keeps_deadline_and_checks_worker_environment():
    p = resolve(ROOT / "experiments/apertus2-primus268-attention-ic6430be1510f",
                site=ROOT / "config.toml", submit=True, nodelist=HOST, reservation="cscs",
                time="00:20:00", cpus_per_task=48, cpu_bind="map_ldom:0,1,2,3")
    env = dict(p["environment"], SLURM_JOB_NODELIST=HOST, SLURM_PROCID="0", SLURM_LOCALID="0",
               SLURM_NODEID="0", SLURM_NTASKS="4")
    assert ATTENTION["validate_launch"](p, env, HOST) == 0
    with pytest.raises(ValueError, match="compiler"):
        ATTENTION["validate_launch"](p, dict(env, MAX_JOBS="2"), HOST)
    p["procedure"]["timeout"] += 1
    with pytest.raises(ValueError, match="launch"):
        ATTENTION["validate_launch"](p, env, HOST)
