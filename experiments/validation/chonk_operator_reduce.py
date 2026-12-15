#!/usr/bin/env python3
"""Reduce the bounded Chonk ROCpd capture without comparing clocks across nodes."""

import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
from statistics import median


MARKER = re.compile(r"apertus-ops-u(\d+)-c(\d+)\.(.+)")
EP = re.compile(r"uccl::(?:internode|intranode)::(\w+)<")
DENSE_GEMM = re.compile(r"(^Cijk_|xdl_gemm|gemm_dpp)")


def union_ns(spans):
    """Count concurrent GPU intervals once, regardless of queue."""
    return sum(stop - start for start, stop in merge_spans(spans))


def merge_spans(spans):
    """Normalize possibly overlapping GPU intervals to one ordered list."""
    merged = []
    for start, end in sorted(spans):
        if merged and start <= merged[-1][1]:
            merged[-1] = merged[-1][0], max(end, merged[-1][1])
        else:
            merged.append((start, end))
    return merged


def overlap_ns(left, right):
    """Measure simultaneous activity by intersecting two interval unions."""
    left, right = merge_spans(left), merge_spans(right)
    i = j = total = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        total += max(0, min(b, d) - max(a, c))
        if b <= d:
            i += 1
        else:
            j += 1
    return total


def head_gemm_role(operator, kernel, grid):
    """Recognize the frozen 512-token head's hipBLASLt shapes, not generic GEMMs."""
    if operator not in ("lm-head.forward", "lm-head.backward") or not DENSE_GEMM.search(kernel):
        return None
    if kernel.startswith("Cijk_Alik_Bljk_") and grid == (228864, 2, 1):
        return "projection" if operator.endswith(".forward") else "logits-replay"
    if operator.endswith(".backward"):
        if kernel.startswith("Cijk_Ailk_Bljk_") and grid == (57344, 1, 1):
            return "dgrad"
        if kernel.startswith("Cijk_Ailk_Bjlk_") and grid in ((3584, 64, 1), (3584, 27, 1)):
            return "wgrad-tile"
    return "unresolved"


def head_gemm_coverage(sequence):
    """Check the recorded launch sequence against the signed chunked-head loops."""
    roles = [role for _, role in sorted(sequence)]
    expected_forward = ["projection"] * 16
    # 200064 padded vocabulary entries split into 25 tiles of at most 8192.
    expected_backward = (["logits-replay", "dgrad"] + ["wgrad-tile"] * 25) * 16
    return roles in (expected_forward, expected_backward)


def categories(operator, kernel):
    """Keep inclusive scopes, plus exact matrix multiply and EP kernel labels."""
    if operator.startswith("expert.gemm.") and "te_kittens::cdna3::blockwise_fp8" not in kernel:
        # A GEMM wrapper can also launch auxiliary work; keep its time separate.
        yield operator + ".auxiliary"
    elif operator:
        yield operator
        if operator.startswith("expert.gemm."):
            yield "expert.gemm.total"
    if operator.startswith("lm-head."):
        direction = operator.split(".")[1]
        yield f"lm-head.{direction}.inclusive"
        yield "lm-head.total"
    if operator.startswith("replay.") or operator == "expert.gemm.fc1_recompute_fwd":
        yield "replay.total"
    if match := EP.search(kernel):
        yield "ep.kernel." + match[1]
        yield "ep.kernel.total"
    elif "uccl::" in kernel:
        yield "ep.kernel.other"
        yield "ep.kernel.total"
    if "ncclDevKernel" in kernel or kernel.startswith("ncclKernel"):
        yield "rccl"
    if DENSE_GEMM.search(kernel):
        yield "named.dense-gemm"
        if operator in ("lm-head.forward", "lm-head.backward"):
            yield operator + ".named-gemm"
        else:
            yield "named.non-head-gemm"
    if "fmha_bwd" in kernel.lower():
        yield "named.attention-backward"
    if not operator:
        yield "unattributed"


def quantiles(values):
    """Summarize observed elapsed values in milliseconds."""
    values = sorted(values)
    n = len(values)
    return dict(n=n, min_ms=values[0] / 1e6, median_ms=median(values) / 1e6,
                p90_ms=values[(9 * n + 9) // 10 - 1] / 1e6, max_ms=values[-1] / 1e6)


def reduce_rank(db, rank):
    """Link kernel and HIP event dispatches to the host scope through stack IDs."""
    operators, windows = {}, {}
    for name, start, end, stack in db.execute(
        """SELECT R.string,T.start,T.end,E.stack_id FROM rocpd_region T
        JOIN rocpd_string R ON T.guid=R.guid AND T.name_id=R.id
        JOIN rocpd_event E ON T.guid=E.guid AND T.event_id=E.id
        WHERE R.string LIKE 'apertus-ops-%' OR R.string LIKE 'apertus-update-%'"""
    ):
        if m := MARKER.fullmatch(name):
            operators[stack] = (int(m[1]), int(m[2]), m[3], start, end)
        elif m := re.fullmatch(r"apertus-update-(\d+)-(steady|optimizer)", name):
            windows[int(m[1]), m[2]] = (start, end)
    if set(windows) != {(u, phase) for u in (3, 4) for phase in ("steady", "optimizer")} or not operators:
        raise ValueError(f"rank {rank}: incomplete operator capture")

    apis = {stack: (name, start, end, parent) for name, start, end, stack, parent in db.execute(
        """SELECT R.string,T.start,T.end,E.stack_id,E.parent_stack_id FROM rocpd_region T
        JOIN rocpd_string R ON T.guid=R.guid AND T.name_id=R.id
        JOIN rocpd_event E ON T.guid=E.guid AND T.event_id=E.id
        WHERE R.string LIKE 'hip%Launch%' OR R.string LIKE 'hip%Event%'
        OR R.string LIKE 'nvte%'"""
    ) if stack}
    aliases = {}

    def operator_for(stack):
        """Resolve a kernel or event's parent API; never join zero stack or correlation IDs."""
        if stack not in aliases:
            seen = set()
            key = stack
            while key in apis and key not in seen:
                seen.add(key)
                key = apis[key][3]
            aliases[stack] = operators.get(key)
        return aliases[stack]

    spans = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(Counter)
    phases = sorted((lo, hi, u, p) for (u, p), (lo, hi) in windows.items())
    ends = [hi for _, hi, _, _ in phases]
    delays = defaultdict(list)
    durations = defaultdict(list)
    head_sequences = defaultdict(list)
    ep_other = defaultdict(list)
    for start, end, kernel, stack, gx, gy, gz in db.execute(
        """SELECT K.start,K.end,S.display_name,E.parent_stack_id,K.grid_size_x,K.grid_size_y,K.grid_size_z
        FROM rocpd_kernel_dispatch K
        JOIN rocpd_event E ON K.guid=E.guid AND K.event_id=E.id
        JOIN rocpd_info_kernel_symbol S ON K.guid=S.guid AND K.kernel_id=S.id
        WHERE K.start<? AND K.end>?""", (phases[-1][1], phases[0][0]),
    ):
        record = operator_for(stack)
        role = head_gemm_role(record[2], kernel, (gx, gy, gz)) if record else None
        if role and stack in apis:
            head_sequences[record[:3]].append((apis[stack][1], role))
        i = bisect_right(ends, start)
        if i == len(phases):
            continue
        lo, hi, update, phase = phases[i]
        clipped = max(lo, start), min(hi, end)
        if clipped[1] <= clipped[0]:
            continue
        key = update, phase
        label = record[2] if record and record[0] == update else ""
        spans[key]["all"].append(clipped)
        counts[key]["all"] += 1
        dispatch_categories = list(categories(label, kernel))
        if role and label:
            dispatch_categories.append("lm-head.gemm." + role)
        if "ep.kernel.total" not in dispatch_categories:
            ep_other[key].append(clipped)
        for category in dispatch_categories:
            spans[key][category].append(clipped)
            counts[key][category] += 1
        if label.endswith((".layout", ".buffer")) and label.startswith("ep.") and stack in apis:
            family = EP.search(kernel)
            if family:
                slot = update, label, family[1]
                # A kernel can start before its host launch call returns.
                delays[slot].append(max(0, start - apis[stack][2]))
                durations[slot].append(end - start)

    dependencies = defaultdict(list)
    first_records = defaultdict(list)
    waits = []
    for name, start, end, handle, source, queue, parent in db.execute(
        "SELECT name,start,end,hip_event_handle,source_queue_id,queue_id,parent_stack_id FROM hip_events "
        "WHERE start BETWEEN ? AND ? AND hip_event_handle>0",
        (phases[0][0], phases[-1][1]),
    ):
        if parent not in apis:
            continue
        api_start = apis[parent][1]
        if name == "HIP_EVENT_RECORD":
            first_records[handle, queue].append((api_start, end))
        elif name == "HIP_EVENT_WAIT":
            op = operator_for(parent)
            if op and op[2].startswith("ep.") and op[2].endswith((".consumer-wait", ".buffer", ".layout")):
                waits.append((op, api_start, start, end, handle, source, queue))
    for values in first_records.values():
        values.sort()
    # Keep unmatched waits visible. A recycled handle is matched only to
    # the latest earlier record on its stated source queue in this rank.
    event_counts = defaultdict(Counter)
    for (update, _, label, _, _), api_start, start, end, handle, source, queue in waits:
        slot = update, label
        event_counts[slot]["waits"] += 1
        if source != queue:
            event_counts[slot]["cross_queue"] += 1
        candidates = first_records[handle, source]
        previous = bisect_left(candidates, (api_start, 0)) - 1
        if previous >= 0:
            record_end = candidates[previous][1]
            if record_end <= end:
                event_counts[slot]["paired"] += 1
                dependencies[slot].append(max(0, record_end - start))

    rows = []
    for (update, phase), (start, end) in sorted(windows.items()):
        row = dict(rank=rank, update=update, window=phase, wall_ms=(end - start) / 1e6,
                   gpu_ms={k: union_ns(v) / 1e6 for k, v in sorted(spans[update, phase].items())},
                   kernel_counts=dict(counts[update, phase]))
        if phase == "steady":
            key = update, phase
            ep = spans[key]["ep.kernel.total"]
            ep_ns = union_ns(ep)
            row["ep_gpu_overlap"] = dict(
                without_non_ep_ms=(ep_ns - overlap_ns(ep, ep_other[key])) / 1e6,
                with_named_gemm_ms=overlap_ns(ep, spans[key]["named.dense-gemm"] + spans[key]["expert.gemm.total"]) / 1e6,
                with_lm_head_ms=overlap_ns(ep, spans[key]["lm-head.total"]) / 1e6,
            )
            row["lm_head_gemm_sequences"] = {
                f"{call}.{op}": dict(count=len(seq), matches_source=head_gemm_coverage(seq))
                for (u, call, op), seq in head_sequences.items() if u == update
            }
            row["ep_return_to_gpu_start"] = {f"{op}:{family}": quantiles(values)
                                             for (u, op, family), values in delays.items() if u == update}
            row["ep_gpu_duration"] = {f"{op}:{family}": quantiles(values)
                                      for (u, op, family), values in durations.items() if u == update}
            row["ep_events"] = {op: dict(stats, pair_record_after_wait_begin=quantiles(dependencies[u, op])
                                         if dependencies[u, op] else None)
                                for (u, op), stats in event_counts.items() if u == update}
        rows.append(row)
    return rows


def main():
    import sqlite3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed run directory")
    parser.add_argument("report", type=Path, help="new JSON report; must not exist")
    args = parser.parse_args()
    out = (args.run / "output").resolve()
    rows = []
    for rank in (0, 16, 32, *range(48, 64)):
        path, = (out / "rocprof" / f"rank-{rank}").rglob("*_results.db")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            rows.extend(reduce_rank(db, rank))
        print(f"Reduced rank {rank}", flush=True)
    with args.report.open("x") as stream:
        json.dump(dict(scope="rank-local GPU interval unions; labels overlap and cannot be added", rows=rows),
                  stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
