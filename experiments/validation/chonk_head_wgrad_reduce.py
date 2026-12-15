#!/usr/bin/env python3
"""Break down the retained Chonk 512-token LM-head wgrad ROCpd capture."""

import argparse
from collections import defaultdict
from contextlib import closing
import json
from pathlib import Path
import re
from statistics import median

from chonk_operator_reduce import head_gemm_role, quantiles, union_ns


HEAD = re.compile(r"apertus-ops-u([34])-c(\d+)\.lm-head\.backward")
WINDOW = re.compile(r"apertus-update-([34])-steady")
VOCAB, HIDDEN, TILE = 200064, 3584, 8192
FULL, TAIL = divmod(VOCAB, TILE)
CHUNKS = 16

REGIONS = """
    SELECT S.string,R.start,R.end,E.stack_id,E.parent_stack_id
    FROM rocpd_region R
    JOIN rocpd_string S ON R.guid=S.guid AND R.name_id=S.id
    JOIN rocpd_event E ON R.guid=E.guid AND R.event_id=E.id
    WHERE
"""


def kernel_role(name, grid):
    """Require both the kernel family and the grid for each wgrad operation."""
    role = head_gemm_role("lm-head.backward", name, grid)
    if role == "wgrad-tile":
        return "gemm.full" if grid[1] == 64 else "gemm.tail"
    if role:
        return role
    if all(s in name for s in ("CUDAFunctor_add<float>", "LoadWithCast", "float, float, c10::BFloat16")):
        for tile, label in ((TILE, "full"), (TAIL, "tail")):
            if grid == (tile * HIDDEN // 32, 1, 1):
                return "add." + label
    if grid == (VOCAB * HIDDEN // 32, 1, 1):
        if "FillFunctor<float>" in name:
            return "zero"
        if "bfloat16_copy_kernel_cuda" in name and "lambda(float)" in name:
            return "cast"
    return "unresolved"


def reduce_call(dispatches, window):
    """Prove the tile pairing in host launch order and the serial GPU order."""
    dispatches = sorted(dispatches)
    expected = (["zero"] * 2 +
                (["logits-replay", "dgrad"] + ["gemm.full", "add.full"] * FULL +
                 ["gemm.tail", "add.tail"]) * CHUNKS + ["cast"] * 2)
    roles = [role for _, _, _, _, role in dispatches]
    if roles != expected:
        i = next((i for i, (a, b) in enumerate(zip(roles, expected)) if a != b),
                 min(len(roles), len(expected)))
        raise ValueError(f"wrong backward sequence: {len(roles)}/{len(expected)} at {i}: {roles[i:i+3]}")
    lo, hi = window
    queues = {queue for _, _, _, queue, _ in dispatches}
    if len(queues) != 1 or any(
        not lo <= begin < end <= hi for _, begin, end, _, _ in dispatches
    ) or any(a[1] > b[1] for a, b in zip(dispatches, dispatches[1:])):
        raise ValueError("backward GPU starts not ordered on one queue inside the window")
    spans = defaultdict(list)
    for _, begin, end, _, role in dispatches:
        spans[role].append((begin, end))
    gemm, add = spans["gemm.full"] + spans["gemm.tail"], spans["add.full"] + spans["add.tail"]
    spans["gemm"] = gemm
    spans["add"] = add
    spans["gemm+add"] = gemm + add
    spans["wgrad"] = gemm + add + spans["zero"] + spans["cast"]
    gaps = defaultdict(list)
    burst = 2 + 2 * (FULL + 1)
    for i in range(2, len(dispatches) - 2, burst):
        tiles = dispatches[i + 2:i + burst]
        for a, b in zip(tiles, tiles[1:]):
            launch, begin = b[:2]
            # A few same-queue timestamps overlap; use unions for activity and retain
            # reported overlaps rather than counting them as negative gaps or concurrency.
            gap = max(0, begin - a[2])
            gaps["gemm-to-add" if b[4].startswith("add.") else "add-to-gemm"].append(gap)
            gaps["before-next-api-entry"].append(max(0, min(begin, launch) - a[2]))
            gaps["timestamp-overlap"].append(max(0, a[2] - begin))
    return spans, gaps


def reduce_rank(db, rank):
    """Read stack-linked GPU dispatches and retain per-call and per-window data."""
    windows, heads = {}, {}
    for name, start, end, stack, _ in db.execute(
        REGIONS + "S.string LIKE 'apertus-ops-%.lm-head.backward' OR S.string LIKE 'apertus-update-%-steady'"
    ):
        if match := HEAD.fullmatch(name):
            heads[stack] = tuple(map(int, match.groups()))
        elif match := WINDOW.fullmatch(name):
            windows[int(match[1])] = (start, end)
    calls = set(heads.values())
    if (set(windows) != {3, 4} or len(heads) != 16 or len(calls) != 16
        or any(sum(u == update and 33 <= c <= 48 for u, c in calls) != 8 for update in windows)):
        raise ValueError(f"rank {rank}: incomplete PP3 backward scopes: {sorted(heads.values())}")
    lo, hi = min(a for a, _ in windows.values()), max(b for _, b in windows.values())
    apis = {stack: (start, parent) for _, start, _, stack, parent in db.execute(
        REGIONS + "R.start>=? AND R.start<? AND (S.string LIKE 'hip%Launch%' OR S.string LIKE 'nvte%')",
        (lo, hi),
    ) if stack}
    launches = {}
    for stack, (start, parent) in apis.items():
        seen = {stack}
        while parent in apis and parent not in seen:
            seen.add(parent)
            parent = apis[parent][1]
        if parent in heads:
            launches[stack] = (start, heads[parent])
    grouped = defaultdict(list)
    for begin, end, kernel, stack, queue, gx, gy, gz in db.execute(
        """SELECT K.start,K.end,S.display_name,E.parent_stack_id,K.queue_id,
                  K.grid_size_x,K.grid_size_y,K.grid_size_z
           FROM rocpd_kernel_dispatch K
           JOIN rocpd_event E ON K.guid=E.guid AND K.event_id=E.id
           JOIN rocpd_info_kernel_symbol S ON K.guid=S.guid AND K.kernel_id=S.id
           WHERE K.start>=? AND K.start<?""", (lo, hi)
    ):
        if stack in launches:
            launch, key = launches[stack]
            grouped[key].append((launch, begin, end, queue, kernel_role(kernel, (gx, gy, gz))))
    if set(grouped) != set(heads.values()):
        raise ValueError(f"rank {rank}: missing backward kernels")
    for update, window in sorted(windows.items()):
        spans, gaps, calls = defaultdict(list), defaultdict(list), []
        for (u, call), dispatches in sorted(grouped.items()):
            if u != update:
                continue
            try:
                by_role, by_gap = reduce_call(dispatches, window)
            except ValueError as exc:
                raise ValueError(f"rank {rank}, update {update}, call {call}: {exc}") from exc
            calls.append(dict(call=call,
                              gpu_ms={k: union_ns(v) / 1e6 for k, v in by_role.items()},
                              gap_ms={k: sum(v) / 1e6 for k, v in by_gap.items()}))
            for k, v in by_role.items():
                spans[k].extend(v)
            for k, v in by_gap.items():
                gaps[k].extend(v)
        yield dict(rank=rank, update=update, calls=calls,
                   gpu_ms={k: union_ns(v) / 1e6 for k, v in spans.items()},
                   kernel={k: quantiles([b - a for a, b in v]) for k, v in spans.items()
                           if k not in {"gemm", "add", "gemm+add", "wgrad"}},
                   gap_ms={k: sum(v) / 1e6 for k, v in gaps.items()},
                   gaps={k: quantiles(v) for k, v in gaps.items()})


def summarize(rows, key):
    """Report variation over rank/update windows, not cross-rank timestamps."""
    result = {}
    for k in rows[0][key]:
        values = [row[key][k] for row in rows]
        result[k] = dict(min=min(values), median=median(values), max=max(values))
    return result


def main():
    import sqlite3

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="completed 807312 operator-profile run directory")
    parser.add_argument("report", type=Path, help="new JSON report; must not exist")
    args = parser.parse_args()
    rows = []
    for rank in range(48, 64):
        path, = (args.run.resolve() / "output" / "rocprof" / f"rank-{rank}").rglob("*_results.db")
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro&immutable=1", uri=True)) as db:
            rows.extend(reduce_rank(db, rank))
        print(f"Reduced rank {rank}", flush=True)
    with args.report.open("x") as stream:
        json.dump(dict(scope="PP3 rank-local intervals, legacy replay trace; not exposed update time",
                       gpu_ms=summarize(rows, "gpu_ms"), gap_ms=summarize(rows, "gap_ms"),
                       rows=rows), stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
