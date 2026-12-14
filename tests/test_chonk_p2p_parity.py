"""CPU contracts for the full-layout batched P2P numerical qualification."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import runpy

import pytest

from apertus_amd.cli import plan
from apertus_amd import runs


ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(ROOT / "experiments/validation/chonk_fnuz_oom.py")
FLAG = V["FC2_STREAM_WAIT_FLAG"]
HOSTS = V["FC2_PAD_REPRO_HOSTS"]


def frozen_pair():
    control = plan(ROOT / "experiments" / V["FC2_STREAM_WAIT_PARITY"], site=ROOT / "config.toml",
                   submit=True, cpus_per_task=48, time="01:45:00", cache_mode="cold",
                   cache_image=True, reservation="cscs", nodelist=HOSTS, cpu_bind="map_ldom:0,1,2,3")
    control["source_snapshot"] = dict(zip(
        ("tree", "sha256", "manifest_sha256"), V["FC2_STREAM_WAIT_SNAPSHOT"], strict=True))
    candidate = deepcopy(control)
    candidate["args"].append(FLAG)
    return control, candidate


@pytest.mark.parametrize("drift", [None, "resources", "environment", "validation", "args"])
def test_only_append_one_flag(drift):
    control, candidate = frozen_pair()
    if drift is None:
        V["verify_p2p_pair"](control, candidate)
        return
    if drift == "args":
        candidate["args"].insert(0, candidate["args"].pop())
    else:
        candidate[drift]["unexpected"] = "drift"
    with pytest.raises(ValueError):
        V["verify_p2p_pair"](control, candidate)


def test_tensor_failures_are_local_exhaustive_and_signed_zero_is_exact():
    compare = V["compare_p2p_vectors"]
    tensors = [[f"tensor{i}", "torch.float32", [2]] for i in range(3)]
    report = dict(tensor_checks=Counter(), max_abs=Counter(), failures=[])
    left = dict(tensors=tensors, values=[1., 2., 3., 4., 0., 0.])
    right = dict(tensors=tensors, values=[1., 2., 3.9, 8., -0., 0.])
    compare(left, right, "initial", dict(rank=0, update=0), report)
    compare(left, right, "grads", dict(rank=0, update=1), report)
    assert report["tensor_checks"] == {"initial": 3, "grads": 3}
    assert [(f["kind"], f["tensor"]) for f in report["failures"]] == [
        ("initial", "tensor1"), ("initial", "tensor2"), ("grads", "tensor1")]


def test_rank_receipts_require_order_shapes_finiteness_and_wgrad_counts(tmp_path):
    stage, rank = 3, 48
    hosts = HOSTS.split(",")
    names = ["0/module.self_attention.proj", "1/module.router.weight", "1/module.experts.linear_fc2.weight0"]
    weights = dict(tensors=[[k, "torch.bfloat16", [2]] for k in names], values=[1.0] * 6)
    grads = dict(tensors=[[k, "torch.float32", [2]] for k in names], values=[0.001] * 6)
    counts = [{"128": n} for n in V["p2p_parity_expert_counts"](stage)]
    row = dict(rank=rank, host=hosts[rank // 4], stream_only=False, initial=weights, updates=[
        dict(update=i, delayed_counts=counts, grad_norm=1.0, loss={"lm loss": 1.0},
             grads=grads, weights=weights) for i in range(1, 5)])
    path = tmp_path / f"p2p-parity-rank-{rank}.json"
    path.write_text(json.dumps(row))
    assert V["p2p_parity_rank"](tmp_path, rank, False, hosts) == row
    for modified in ("host", "count", "shape", "nan"):
        bad = deepcopy(json.loads(json.dumps(row)))
        if modified == "host":
            bad["host"] = hosts[0]
        elif modified == "count":
            bad["updates"][1]["delayed_counts"][0]["128"] -= 1
        elif modified == "shape":
            bad["updates"][1]["weights"]["tensors"][1][2] = [1, 2]
        else:
            bad["updates"][1]["grads"]["values"][1] = float("nan")
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            V["p2p_parity_rank"](tmp_path, rank, False, hosts)


def test_prepare_only_freezes_without_any_scheduler_call(tmp_path, monkeypatch):
    control, _ = frozen_pair()
    control["data_root"] = str(tmp_path)
    source = tmp_path / "source"
    source.mkdir()
    (source / "manifest.json").write_text("{}")
    monkeypatch.setattr(runs.sources, "prepare", lambda *a, **kw: {
        **control["source_snapshot"], "directory": str(source), "files": ["pretrain_gpt.py"]})
    monkeypatch.setattr(runs.sources, "freeze_auxiliary_file", lambda *a: a[-1].write_text("# test\n"))
    monkeypatch.setattr(runs, "cache_image", lambda *a: None)
    monkeypatch.setattr(runs.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected subprocess"))
    directory = runs.run(control, prepare_only=True)
    assert (directory / "job.sh").is_file() and (directory / "container.toml").is_file()
    assert json.loads((directory / "launch.json").read_text())["status"] == "prepared"
    assert not (directory / "submission.json").exists()
