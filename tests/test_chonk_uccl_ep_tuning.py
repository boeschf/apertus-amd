"""CPU contracts for the EP16 tuning matrix and result reduction."""

from collections import Counter
from pathlib import Path
import runpy
import tomllib

import pytest


ROOT = Path(__file__).resolve().parents[1] / "experiments"
V = runpy.run_path(str(ROOT / "validation/chonk_uccl_ep_tuning.py"))


def test_fixed_route_covers_all_ranks_and_balances_experts():
    route = V["routing"]
    assert V["TOKENS"] % 256 == 0  # The fixture repeats every 256 token IDs.
    for source in range(V["WORLD"]):
        counts = Counter()
        for token in range(256):
            experts = [route(token, source, slot) for slot in range(V["TOPK"])]
            assert len({expert // 16 for expert in experts}) == V["TOPK"]
            counts.update(experts)
        assert counts == dict.fromkeys(range(V["EXPERTS"]), V["TOPK"])


def test_chunk_trials_change_only_one_effective_field():
    choices = V["choices"]
    for sms in (16, 20, 24):
        env, stock = choices(sms, "stock")
        assert not env and stock == [[sms, 36, 288, 20, 140], [sms, 4, 288, 12, 132]]
        for label in ("dispatch14", "dispatch28", "combine6", "combine22"):
            env, trial = choices(sms, label)
            side = int(label.startswith("combine"))
            assert list(env) == [V["TUPLE_ENV"][side]]
            assert [(i, j) for i in range(2) for j in range(5) if trial[i][j] != stock[i][j]] == [(side, 3)]
            _, intra_send, intra_recv, inter_send, inter_recv = trial[side]
            assert 0 < intra_send < intra_recv and 0 < inter_send <= inter_recv // 2
            if side:
                assert intra_recv % 4 == 0 and intra_recv // 4 > max(intra_send, inter_send) and inter_send >= 4
    with pytest.raises(ValueError):
        choices(21, "stock")


def test_suites_share_image_and_timeout_and_bracket_each_sweep():
    def recipe(name):
        return tomllib.loads((ROOT / f"chonk-uccl-ep16-{name}-primus268/experiment.toml").read_text())

    stage1, stage2 = recipe("sms"), recipe("chunks")
    assert stage1["image"] == stage2["image"]
    assert stage1["environment"] == stage2["environment"]
    sms, chunks = stage1["procedure"], stage2["procedure"]
    assert sms["timeout"] == chunks["timeout"] == 240
    assert [row[-3:] for row in sms["commands"]] == [
        ["20", "stock", "stock-before"], ["16", "stock", "sms16"],
        ["24", "stock", "sms24"], ["20", "stock", "stock-after"],
    ]
    assert [row[-3:] for row in chunks["commands"]] == [
        ["24", "stock", "stock-before"], ["24", "dispatch14", "dispatch14"],
        ["24", "combine22", "combine22"], ["24", "dispatch28", "dispatch28"],
        ["24", "combine6", "combine6"], ["24", "stock", "stock-after"],
    ]


def test_reduction_is_worst_rank_per_sample_and_requires_all_legs():
    rows = []
    for rank in range(V["WORLD"]):
        rows.append(dict(rank=rank, status="passed", legs=list(V["LEGS"]),
                         samples_ms=[rank + i + 1 for i in range(V["SAMPLES"])],
                         leg_diagnostic_ms=[[rank + j + 1 for j in range(4)] for _ in range(V["LEG_SAMPLES"])]))
    summary = V["summarize"](rows)
    assert summary["samples_ms"] == list(range(16, 48))
    assert summary["median_ms"] == 31.5
    assert summary["diagnostic_leg_samples_ms"]["reverse-combine-bf16"] == [19] * V["LEG_SAMPLES"]
    with pytest.raises(ValueError):
        V["summarize"](rows[:-1])
    rows[0]["leg_diagnostic_ms"][0][0] = float("nan")
    with pytest.raises(ValueError):
        V["summarize"](rows)
