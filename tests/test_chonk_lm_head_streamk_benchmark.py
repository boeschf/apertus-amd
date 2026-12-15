"""CPU contracts for the matched exact-shape GEMM benchmark."""

from pathlib import Path
import runpy

import pytest


ROOT = Path(__file__).resolve().parents[1]
V = runpy.run_path(ROOT / "experiments/validation/chonk_lm_head_streamk_benchmark.py")
ALGORITHMS = (V["BASELINE"], V["CANDIDATE"])


def samples():
    return [dict(pair=pair, arm=arm, algorithm=ALGORITHMS[arm],
                 block_ms=(2.0 if arm == 0 else 1.0) * V["CALLS"], calls=V["CALLS"])
            for pair, order in enumerate(V["pair_orders"]()) for arm in order]


def test_counterbalanced_paired_timings_keep_every_sample():
    orders = V["pair_orders"]()
    assert len(orders) == V["PAIRS"] and orders.count((0, 1)) == orders.count((1, 0))
    assert orders[-1][-1] == 0  # The final timed output checked against FP32 is the baseline.
    result = V["timing_summary"](samples())
    assert result["paired_speedup"] == 2 and result["candidate_faster_pairs"] == V["PAIRS"]
    assert result["arms"][76348] == dict(median_ms=2.0, min_ms=2.0, max_ms=2.0)
    assert result["arms"][84216] == dict(median_ms=1.0, min_ms=1.0, max_ms=1.0)


@pytest.mark.parametrize("fault", ["missing", "order", "algorithm", "calls", "zero", "nan"])
def test_reject_incomplete_or_invalid_timing(fault):
    rows = samples()
    if fault == "missing":
        rows.pop()
    elif fault == "order":
        rows[0], rows[1] = rows[1], rows[0]
    elif fault == "algorithm":
        rows[0]["algorithm"] = 84216
    elif fault == "calls":
        rows[0]["calls"] -= 1
    else:
        rows[0]["block_ms"] = float("nan") if fault == "nan" else 0
    with pytest.raises(ValueError):
        V["timing_summary"](rows)
