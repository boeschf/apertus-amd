"""CPU coverage for the in-place wgrad qualification contract."""

from pathlib import Path
import runpy

import pytest


ALIAS = runpy.run_path(
    Path(__file__).resolve().parents[1] / "experiments/validation/chonk_lm_head_fp32_wgrad_alias.py"
)


def test_case_signs_cancel_and_keep_nonzero_initial_accumulator():
    initial, steps = ALIAS["cases"]("nonzero_cancellation")
    assert initial == 0.125 and len(steps) == 16
    assert all((i + 4, d) == negative for (i, d), negative in zip(steps[::2], steps[1::2]))
    initial, steps = ALIAS["cases"]("zero")
    assert initial == 0 and len(steps) == 16 and all(i < 4 for i, _ in steps)


@pytest.fixture
def receipts():
    return [dict(width=w, id=a, mode=m, passed=True, launches=16)
            for w, ids in ALIAS["IDS"].items() for a in ids for m in ALIAS["TESTS"]]


def test_alias_report_requires_at_least_one_candidate_for_both_cases(receipts):
    make_report = ALIAS["make_report"]
    assert make_report(receipts)["status"] == "passed"
    tile = receipts[0]["width"]
    receipts[0]["launches"] = 15
    assert receipts[0]["id"] not in make_report(receipts)["eligible"][tile]
    for receipt in receipts:
        if receipt["width"] == tile and receipt["mode"] == "zero":
            receipt["passed"] = False
    assert make_report(receipts)["status"] == "failed"
    with pytest.raises(ValueError, match="incomplete or duplicate"):
        make_report(receipts[:-1] + receipts[:1])


def paired(pairs, base=1.0, fused=0.95):
    return [
        dict(pair=p, arm=a, event_ms=(ms := base if a == ALIAS["STOCK"] else fused), wall_ms=ms)
        for p in range(pairs) for a in ALIAS["pair_order"](p)
    ]


def test_benchmark_is_one_statement_change():
    source = "unchanged head\n" + ALIAS["STOCK_LINE"] + "\nunchanged return\n"
    rendered = ALIAS["candidate_source"](source)
    assert rendered == "unchanged head\n" + ALIAS["FUSED_LINE"] + "\nunchanged return\n"
    for changed in ("", source + source, rendered, source.replace(".add_", ".add")):
        with pytest.raises(ValueError, match="unexpected"):
            ALIAS["candidate_source"](changed)


def test_report_applies_paired_gate_and_retains_losses():
    rows = paired(12)
    result = ALIAS["paired_summary"](rows, 12)
    assert result["event_ms"]["paired_reduction_pct"] == pytest.approx(5.0)
    assert result["event_ms"]["wins"] == 12
    memory = {a: dict(before=100, peak=800, hip_free_before=1, hip_free_after=1)
              for a in (ALIAS["STOCK"], ALIAS["FUSED"])}
    assert ALIAS["eligible"](result, memory)
    assert not ALIAS["eligible"](ALIAS["paired_summary"](paired(12, fused=0.99), 12), memory)
    memory[ALIAS["FUSED"]]["peak"] += 1
    assert not ALIAS["eligible"](result, memory)
    with pytest.raises(ValueError, match="missing, reordered"):
        ALIAS["paired_summary"](rows[:-1], 12)
    rows[0]["event_ms"] = float("nan")
    with pytest.raises(ValueError, match="invalid timing"):
        ALIAS["paired_summary"](rows, 12)


def test_tile_choice_is_independent_for_each_shape():
    tiles, expected = {}, {}
    for idx, (n, algorithms) in enumerate(ALIAS["IDS"].items()):
        expected[str(n)] = algorithms[idx]
        tiles[str(n)] = {str(i): [dict(calls=ALIAS["TILE_CALLS"], **row) for row in paired(
            ALIAS["TILE_PAIRS"], fused=0.75 if i == algorithms[idx] else 1.1)] for i in algorithms}
    assert ALIAS["choose_tiles"](tiles) == expected
    tiles[str(n)].pop(str(algorithms[-1]))
    with pytest.raises(ValueError, match="incomplete timing shortlist"):
        ALIAS["choose_tiles"](tiles)
