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
