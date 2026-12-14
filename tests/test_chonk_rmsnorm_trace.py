import io
from pathlib import Path
import runpy

import pytest


summarize = runpy.run_path(
    str(Path(__file__).resolve().parents[1] / "experiments/validation/chonk_rmsnorm_trace.py")
)["summarize"]

HEADER = "Agent_Id,Kernel_Name,Start_Timestamp,End_Timestamp\n"
TE = "transformer_engine::normalization::rmsnorm_"


def test_separates_tuned_kernels_and_unions_out_of_order_general_dispatches():
    trace = io.StringIO(HEADER + (
        f"gpu,{TE}fwd_general_kernel<traits>,3,7\n"
        f"gpu,{TE}bwd_finalize_general_kernel<traits>,7,9\n"
        f'gpu,"{TE}bwd_general_kernel<a, b>",1,5\n'
        f"gpu,{TE}fwd_tuned_kernel<traits>,1,10\n"
        "gpu,triton_other_rmsnorm,0,20\n"
    ))
    report = summarize(trace)
    assert report["dispatch_span_s"] == 20e-9
    assert report["te_general_union_s"] == 8e-9
    assert report["te_general_share_of_dispatch_span_pct"] == 40
    assert report["kernels"]["bwd_general_kernel"] == {
        "calls": 1, "summed_s": 4e-9, "median_us": 0.004,
    }
    assert len(report["kernels"]) == 4


@pytest.mark.parametrize("trace", [
    f"gpu,{TE}fwd_general_kernel<x>,2,1\n",
    f"gpu,{TE}fwd_general_kernel<x>,1,2\nother,unrelated,0,3\n",
    "gpu,unrelated,0,2\n",
])
def test_rejects_invalid_or_unusable_traces(trace):
    with pytest.raises(ValueError):
        summarize(io.StringIO(HEADER + trace))
