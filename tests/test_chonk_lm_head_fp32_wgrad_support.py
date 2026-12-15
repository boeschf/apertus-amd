"""CPU tests for the descriptor-only wgrad query receipts."""

from pathlib import Path
import runpy

import pytest


SUPPORT = runpy.run_path(
    Path(__file__).resolve().parents[1] / "experiments/validation/chonk_lm_head_fp32_wgrad_support.py"
)
PARSE = SUPPORT["parse_query"]
GOOD = """preamble ignored
WGRAD library 100401 39d8d603abc
WGRAD shape 8192 3 ok
WGRAD algo 8192 0 123 0 0 kernel_full
WGRAD algo 8192 1 124 0 1024 kernel_over_budget
WGRAD reject 8192 2 7
WGRAD shape 3456 2 ok
WGRAD algo 3456 0 50 7 0 -
WGRAD algo 3456 1 51 0 128 kernel_tail
"""


def test_support_receipt_distinguishes_heuristic_and_beta_one_results():
    result = PARSE(GOOD, 1024)
    assert result["both_have_eligible_algorithms"]
    full = result["tiles"][8192]["results"]
    tail = result["tiles"][3456]["results"]
    assert [r["eligible"] for r in full] == [True, False, False]
    assert tail[0]["beta_one_status"] == 7 and tail[0]["workspace_bytes"] is None
    assert tail[1]["eligible"]


@pytest.mark.parametrize("status", ["ok", "not_supported"])
def test_support_query_preserves_empty_shortlist(status):
    result = PARSE(GOOD.split("WGRAD shape 3456")[0] + f"WGRAD shape 3456 0 {status}\n", 1024)
    assert result["tiles"][3456]["results"] == []
    assert not result["both_have_eligible_algorithms"]


@pytest.mark.parametrize(("old", "new"), [
    ("100401", "100402"),
    ("8192 3 ok", "8192 2 ok"),
    ("8192 3 ok", "8192 3 not_supported"),
    ("3456 1 51", "3456 0 51"),
    ("0 128 kernel_tail", "0 128 -"),
    ("7 0 -", "7 0 kernel_rejected"),
])
def test_support_query_rejects_inconsistent_receipts(old, new):
    with pytest.raises(ValueError):
        PARSE(GOOD.replace(old, new), 1024)
