#!/usr/bin/env python3
"""Summarize TE RMSNorm dispatches in one rank's ROCprof kernel CSV."""

import argparse
import csv
import json
from pathlib import Path
from statistics import median


def interval_union(intervals):
    """Count each nanosecond of activity once, including across streams."""
    end = total = 0
    for start, stop in sorted(intervals):
        total += max(0, stop - max(start, end))
        end = max(end, stop)
    return total


def summarize(stream):
    """Group TE general and tuned norm kernels without guessing input widths."""
    rows = csv.reader(stream)
    header = next(rows)
    agent, name, start, stop = map(header.index, (
        "Agent_Id", "Kernel_Name", "Start_Timestamp", "End_Timestamp",
    ))
    groups = {}
    first, last = float("inf"), 0
    agents = set()
    for row in rows:
        begin, end = int(row[start]), int(row[stop])
        if begin < 0 or end < begin:
            raise ValueError(f"invalid timestamps at CSV line {rows.line_num}")
        first, last = min(first, begin), max(last, end)
        agents.add(row[agent])
        symbol = row[name]
        if "transformer_engine::normalization::rmsnorm_" not in symbol:
            continue
        kernel = symbol.split("transformer_engine::normalization::rmsnorm_", 1)[1].split("<", 1)[0]
        groups.setdefault(kernel, []).append((begin, end))
    if len(agents) != 1 or last <= first or not groups:
        raise ValueError("expected a nonempty single-GPU trace with native TE RMSNorm dispatches")

    general_ns = interval_union(
        interval for kernel, intervals in groups.items()
        if kernel.endswith("_general_kernel") for interval in intervals
    )
    span = last - first
    return {
        "dispatch_span_s": span / 1e9,
        "te_general_union_s": general_ns / 1e9,
        "te_general_share_of_dispatch_span_pct": 100 * general_ns / span,
        "kernels": {
            kernel: {
                "calls": len(spans),
                "summed_s": sum(end - start for start, end in spans) / 1e9,
                "median_us": median(end - start for start, end in spans) / 1e3,
            }
            for kernel, spans in sorted(groups.items())
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", nargs="+", type=Path)
    args = parser.parse_args()
    for path in args.traces:
        with path.open(newline="") as stream:
            print(json.dumps({"trace": str(path), **summarize(stream)}, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
