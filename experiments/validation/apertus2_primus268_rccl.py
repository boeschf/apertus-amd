"""Run the refreshed image's RCCL tests and retain native results for both IPC policies."""

from collections import Counter
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

from apertus_amd.artifacts import sha256, write_json


IMAGE = "c6430be1510f190e634ac34add34aa20259ac6b2f82edb5b0d7de668d4e6d868"
BINARIES = {
    "all_reduce_perf": "180fd8f4c4afc9b749e6445795b85885d71e78bd160435a802cbd881dc206a7f",
    "alltoall_perf": "f90ff7ce0ddb80b4a41778143fe241b065947e98ab40d10904867e6794134a39",
    "alltoallv_perf": "9a9b6daf0123442efe49880cf4213107d361a5d1e3b3875647e811bbfe8a297d",
    "sendrecv_perf": "6aee1d1221c4cf9949086779656c2ff27c78fcac99f5aa0cfe481e48b386779f",
}
RCCL_ROOT = Path("/opt/alps/rocm/rccl")
PREFIX = ["python3", "-u", "/apertus/validation.py"]


def check_matrix(plan):
    """Reject accidental deviations from the pinned, isolated P2P toggle."""
    r = plan["resources"]
    hosts = r.get("nodelist", "").split(",")
    expected = [[*PREFIX, "route", x, "all_reduce_perf", "64M", "5", "2"] for x in ("1", "0")]
    expected += [[*PREFIX, "timed", x, name, "64M", *(("100", "10") if name == "sendrecv_perf" else ("20", "5"))]
                 for name in BINARIES for x in ("1", "0", "0", "1")]
    if (plan["image"]["sha256"] != IMAGE or plan["procedure"]["commands"] != expected
            or len(hosts) not in (1, 2) or len(hosts) != r["nodes"] or len(set(hosts)) != len(hosts)
            or r["gpus_per_node"] != 4 or r["distribution"] != "block:block"):
        raise ValueError("unexpected Primus 26.8 RCCL benchmark matrix")
    return hosts


def parse_table(text, benchmark, hosts, *, route):
    """Read every reported sample and require the native zero-error completion footer."""
    if (re.findall(r"(?m)^# Out of bounds values\s*:\s*(.*)$", text) != ["0 OK"]
            or re.findall(r"(?m)^# Collective test concluded: (\S+)\s*$", text) != [benchmark]
            or re.findall(r"\brccl-library=(\d+)\b", text) != ["23004"]):
        raise ValueError("missing RCCL 2.30.4 or zero-error completion evidence")
    placed = [(int(rank), host.split(".", 1)[0], int(device)) for rank, host, device in re.findall(
        r"(?m)^#\s+Rank\s+(\d+)\s+Group\s+\d+\s+Pid\s+\d+\s+on\s+(\S+)\s+device\s+(\d+)", text)]
    if placed != [(rank, hosts[rank//4], rank % 4) for rank in range(4*len(hosts))]:
        raise ValueError("native rank/GPU placement differs from approved block placement")
    rows = []
    for line in text.splitlines():
        columns = line.split()
        if len(columns) != 13 or not columns[0].isdigit() or not columns[1].isdigit():
            continue
        out, inplace = [list(map(float, columns[start:start+3])) for start in (5, 9)]
        if (any(not math.isfinite(x) or x < 0 for x in out + inplace)
                or out[0] <= 0 or columns[8] != "0" or columns[12] not in {"0", "N/A"}
                or benchmark == "all_reduce_perf" and columns[12] != "0"):
            raise ValueError(f"invalid RCCL timing or correctness row: {line}")
        rows.append(dict(bytes=int(columns[0]), count=int(columns[1]), dtype=columns[2],
                         redop=columns[3], root=int(columns[4]), out=out, inplace=inplace,
                         inplace_validated=columns[12] == "0"))
    if not rows or rows[-1]["bytes"] != 64 * 2**20:
        raise ValueError("RCCL test did not reach the 64 MiB endpoint")
    if route and any(r["bytes"] != 64 * 2**20 for r in rows):
        raise ValueError("unexpected message size in the route check")
    if not route and (len(rows) < 20 or rows[0]["bytes"] not in (0, 32)):
        raise ValueError("incomplete RCCL logarithmic message sweep")
    return rows


def run_step(kind, disable, benchmark, end, iters, warmup):
    """Run a fresh native MPI test process on each GPU and record actual rank receipts."""
    plan = json.loads(Path("/apertus/resolved.json").read_text())
    hosts = check_matrix(plan)
    index = int(Path.cwd().name)
    if [*PREFIX, kind, disable, benchmark, end, iters, warmup] != plan["procedure"]["commands"][index]:
        raise ValueError("step differs from the approved matrix")
    rank, node, local, world = (int(os.environ[k]) for k in
                                ("SLURM_PROCID", "SLURM_NODEID", "SLURM_LOCALID", "SLURM_NTASKS"))
    host = socket.gethostname().split(".", 1)[0]
    if (world != len(hosts)*4 or not 0 <= rank < world or divmod(rank, 4) != (node, local)
            or host != hosts[node]):
        raise ValueError("step rank is not on its approved node")
    exe = Path("/usr/local/bin") / benchmark
    if sha256(exe) != BINARIES[benchmark]:
        raise ValueError("RCCL test binary differs from the reviewed image")
    env = dict(os.environ, NCCL_P2P_DISABLE=disable, NCCL_DEBUG="INFO" if kind == "route" else "WARN")
    env.pop("NCCL_DEBUG_SUBSYS", None)
    if kind == "route":
        env["NCCL_DEBUG_SUBSYS"] = "INIT,NET,GRAPH,P2P,ENV"
    libraries = subprocess.check_output(["ldd", str(exe)], env=env, text=True, timeout=10)
    linked, = re.findall(r"(?m)^\s*lib(?:rccl|nccl)\.so\S*\s+=>\s+(/\S+)", libraries)
    if not Path(linked).resolve().is_relative_to(RCCL_ROOT):
        raise ValueError(f"unexpected RCCL library: {linked}")
    cmd = [str(exe), "-b", end if kind == "route" else "32", "-e", end, "-f", "2",
           "-g", "1", "-n", iters, "-w", warmup, "-c", "1"]
    # Preserve the vendor output even if it fails; do not treat a zero exit as a numerical pass.
    with Path(f"rccl-native-rank-{rank}.log").open("x") as stream:
        subprocess.run(cmd, env=env, text=True, stdout=stream, stderr=subprocess.STDOUT, check=True)
    row = dict(rank=rank, host=host, local=local, kind=kind, disable=disable, benchmark=benchmark,
               library=str(Path(linked).resolve()))
    if rank == 0:
        row["rows"] = parse_table(Path("rccl-native-rank-0.log").read_text(), benchmark, hosts, route=kind == "route")
    write_json(Path(f"rccl-check-rank-{rank}.json"), row)


def summarize(directory):
    """Summarize per-size repeats and actual route evidence from a completed allocation."""
    plan = json.loads((directory/"resolved.json").read_text())
    hosts = check_matrix(plan)
    result = json.loads((directory/"result.json").read_text())
    if result["status"] != "passed" or len(result["commands"]) != len(plan["procedure"]["commands"]):
        raise ValueError("not a completed RCCL benchmark matrix")
    routes, timings = {}, {}
    for i, command in enumerate(plan["procedure"]["commands"]):
        out = directory/"output"/str(i)
        kind, disable, name = command[3:6]
        for rank in range(4*len(hosts)):
            row = json.loads((out/f"rccl-check-rank-{rank}.json").read_text())
            if (row["rank"], row["host"], row["local"], row["kind"], row["disable"], row["benchmark"]) != (
                    rank, hosts[rank//4], rank % 4, kind, disable, name):
                raise ValueError(f"mismatched rank receipt in step {i}, rank {rank}")
        if kind == "route":
            counts = Counter()
            for rank in range(4*len(hosts)):
                text = (out/f"rccl-native-rank-{rank}.log").read_text()
                counts.update(re.findall(r"\bvia (P2P/\S+|SHM/\S+|NET/AWS Libfabric\S*)", text))
                counts["cxi_provider_messages"] += len(re.findall(r"[Ss]elected provider is cxi\b", text))
            routes[disable] = dict(counts)
        else:
            data = json.loads((out/"rccl-check-rank-0.json").read_text())["rows"]
            timings.setdefault(name, {}).setdefault(disable, []).append(data)
    for name, modes in timings.items():
        sweeps = [tuple((row["bytes"], row["count"], row["dtype"], row["redop"], row["root"])
                        for row in repeat) for repeats in modes.values() for repeat in repeats]
        if len(sweeps) != 4 or any(sweep != sweeps[0] for sweep in sweeps):
            raise ValueError(f"incomparable RCCL sweeps for {name}")
    return dict(status="passed", hosts=hosts, route_log_matches=routes, samples=timings,
                row_metrics=["microseconds", "algorithm_GBps", "bus_GBps"],
                scope="RCCL microbenchmarks; not Chonk correctness or throughput")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["summarize", directory, output]:
            with Path(output).open("x") as stream:
                json.dump(summarize(Path(directory)), stream, indent=2, allow_nan=False)
                stream.write("\n")
        case [*args] if len(args) == 6:
            run_step(*args)
        case _:
            raise SystemExit("expected a frozen benchmark step or summarize")
