"""CPU checks for stack-linked Chonk operator attribution."""

from pathlib import Path
import runpy

import pytest


REDUCE = runpy.run_path(
    Path(__file__).resolve().parents[1] / "experiments/validation/chonk_operator_reduce.py"
)


def test_operator_union_counts_overlap_once():
    assert REDUCE["union_ns"]([(9, 12), (1, 5), (3, 8), (4, 6)]) == 10
    assert REDUCE["union_ns"]([]) == 0
    assert REDUCE["overlap_ns"]([(0, 4), (3, 8)], [(5, 6), (7, 10)]) == 2


def test_head_backward_launch_pattern_checks_order_and_unresolved_shapes():
    role = REDUCE["head_gemm_role"]
    classify = lambda stem, grid: role("lm-head.backward", stem, grid)
    assert classify("Cijk_Alik_Bljk_example", (228864, 2, 1)) == "logits-replay"
    assert classify("Cijk_Ailk_Bljk_example", (57344, 1, 1)) == "dgrad"
    assert classify("Cijk_Ailk_Bjlk_example", (3584, 27, 1)) == "wgrad-tile"
    assert classify("Cijk_Ailk_Bjlk_example", (3584, 28, 1)) == "unresolved"
    sequence = (["logits-replay", "dgrad"] + ["wgrad-tile"] * 25) * 16
    coverage = REDUCE["head_gemm_coverage"]
    assert coverage(list(enumerate(sequence)))
    assert not coverage(list(enumerate(sequence[1:])))
    assert not coverage(list(enumerate(["dgrad", "logits-replay"] + sequence[2:])))


def test_stack_link_through_te_range_and_head_loss():
    sqlite3 = pytest.importorskip("sqlite3")
    with sqlite3.connect(":memory:") as db:
        db.executescript("""
            CREATE TABLE rocpd_region (guid, name_id, event_id, start, end);
            CREATE TABLE rocpd_string (guid, id, string);
            CREATE TABLE rocpd_event (guid, id, stack_id, parent_stack_id);
            CREATE TABLE rocpd_kernel_dispatch (guid, event_id, kernel_id, start, end,
                                                  grid_size_x, grid_size_y, grid_size_z);
            CREATE TABLE rocpd_info_kernel_symbol (guid, id, display_name);
            CREATE TABLE hip_events
              (name, start, end, hip_event_handle, source_queue_id, queue_id, parent_stack_id);
        """)

        def region(event, name, start, end, parent=0):
            db.execute("INSERT INTO rocpd_string VALUES ('p',?,?)", (event, name))
            db.execute("INSERT INTO rocpd_event VALUES ('p',?,?,?)", (event, event, parent))
            db.execute("INSERT INTO rocpd_region VALUES ('p',?,?,?,?)", (event, event, start, end))

        def kernel(event, name, start, end, parent):
            db.execute("INSERT INTO rocpd_info_kernel_symbol VALUES ('p',?,?)", (event, name))
            db.execute("INSERT INTO rocpd_event VALUES ('p',?,?,?)", (event, event, parent))
            db.execute("INSERT INTO rocpd_kernel_dispatch VALUES ('p',?,?,?,?,0,0,0)", (event, event, start, end))

        region(1, "apertus-update-3-steady", 1, 100)
        region(2, "apertus-update-3-optimizer", 110, 120)
        region(3, "apertus-update-4-steady", 130, 200)
        region(4, "apertus-update-4-optimizer", 210, 220)
        region(5, "apertus-ops-u3-c33.expert.gemm.fc2_dgrad", 5, 25)
        region(6, "nvte_multi_tensor_gemm", 6, 24, 5)
        region(7, "hipLaunchKernel", 7, 9, 6)
        kernel(8, "te_kittens::cdna3::blockwise_fp8::micro_tk", 20, 45, 7)
        region(9, "apertus-ops-u3-c33.lm-head.forward.loss", 25, 35)
        region(10, "hipLaunchKernel", 26, 30, 9)
        kernel(11, "cross_entropy", 35, 55, 10)
        kernel(12, "unknown", 50, 75, 0)
        rows = REDUCE["reduce_rank"](db, 48)
    steady = next(r for r in rows if r["update"] == 3 and r["window"] == "steady")
    assert steady["gpu_ms"] == {
        "all": 55 / 1e6,
        "expert.gemm.fc2_dgrad": 25 / 1e6,
        "expert.gemm.total": 25 / 1e6,
        "lm-head.forward.inclusive": 20 / 1e6,
        "lm-head.forward.loss": 20 / 1e6,
        "lm-head.total": 20 / 1e6,
        "unattributed": 25 / 1e6,
    }
