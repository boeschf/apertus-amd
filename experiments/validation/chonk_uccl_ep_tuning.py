"""Screen UCCL EP16 runtime configurations without running a transformer."""

from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import socket
from statistics import median, quantiles
import sys
import tempfile
from time import perf_counter_ns

from apertus_amd.artifacts import write_json


IMAGE = "c6430be1510f190e634ac34add34aa20259ac6b2f82edb5b0d7de668d4e6d868"
BUFFER_SHA256 = "c3f58d83e8d6dfab90533045bcac9b76d742419b392af25e35672c280dad8c5c"
EXTENSION_SHA256 = "b8937437b0fcf0c5674b12a71b4ed15b87a558627ab1e4c070e4ed19058bd438"
WORLD, LOCAL, TOKENS, HIDDEN, TOPK, EXPERTS = 16, 4, 8192, 1792, 8, 256
ROWS = TOKENS * TOPK
WARM, SAMPLES, LEG_SAMPLES = 8, 32, 8
LEGS = ("dispatch-fnuz", "combine-bf16", "cached-dispatch-bf16", "reverse-combine-bf16")
D, C = (36, 288, 20, 128), (4, 288, 12, 128)
CONFIGS = {
    "stock": (None, None), "dispatch14": ((36, 288, 14, 140), None),
    "dispatch28": ((36, 288, 28, 140), None), "combine6": (None, (4, 288, 6, 132)),
    "combine22": (None, (4, 288, 22, 132)),
}
FIELDS = ("num_sms", "num_max_nvl_chunked_send_tokens", "num_max_nvl_chunked_recv_tokens",
          "num_max_rdma_chunked_send_tokens", "num_max_rdma_chunked_recv_tokens")
TUPLE_ENV = ("UCCL_EP_DISPATCH_CONFIG", "UCCL_EP_COMBINE_CONFIG")
PINNED_ENV = {
    "NCCL_P2P_DISABLE": "0", "UCCL_EP_TRANSPORT": "cxi", "UCCL_SOCKET_IFNAME": "hsn",
    "UCCL_CXI_THREADING": "safe",
}
FIXED_DEFAULTS = {"UCCL_IB_MAX_INFLIGHT_NORMAL", "UCCL_IB_MAX_INFLIGHT_BYTES",
                  "UCCL_EP_DISABLE_CPU_AFFINITY", "UCCL_EP_ENABLE_AGGRESSIVE_ATOMIC",
                  "UCCL_RDMA_ADAPTIVE_SLEEP", "EFA_HOME"}


def choices(sms, name):
    """Return only reviewed overrides and the expected normalized native tuples."""
    if sms not in (16, 20, 24) or name not in CONFIGS:
        raise ValueError("unreviewed SM count or chunk configuration")
    overrides = CONFIGS[name]
    effective = []
    for default, override in zip((D, C), overrides, strict=True):
        local_send, local_recv, remote_send, raw_recv = override or default
        recv = (raw_recv + remote_send - 1) // remote_send * remote_send
        effective.append([sms, local_send, local_recv, remote_send, recv])
    return {key: ",".join(map(str, (sms, *override)))
            for key, override in zip(TUPLE_ENV, overrides, strict=True) if override}, effective


def routing(ids, source, slots):
    """Assign eight distinct destination ranks per row and exactly balance each expert."""
    destinations = (ids + source + slots * 3) % WORLD
    experts = (ids // WORLD + slots) % (EXPERTS // WORLD)
    return destinations * (EXPERTS // WORLD) + experts


def placement(env, host, hosts):
    """Require four ordered hosts and the frozen block mapping."""
    rank, node, local = (int(env[key]) for key in ("SLURM_PROCID", "SLURM_NODEID", "SLURM_LOCALID"))
    if (int(env["SLURM_NTASKS"]) != WORLD or len(set(hosts)) != WORLD // LOCAL
            or not 0 <= rank < WORLD or divmod(rank, LOCAL) != (node, local)
            or host.split(".", 1)[0] != hosts[node]):
        raise ValueError("unexpected EP16 rank placement")
    return rank, local


def component(torch, dist, buffer, rank, device):
    """Check exact integer fixtures on all four legs, then measure completion."""
    from deep_ep.utils import EventHandle, EventOverlap

    ids = torch.arange(TOKENS, device=device, dtype=torch.int64)
    slots = torch.arange(TOPK, device=device, dtype=torch.int64)[None, :]
    tag_columns = torch.arange(HIDDEN, device=device) % 5

    def digits(tags, columns):
        return ((tags[:, None] >> (4 * columns[None, :])) & 15)

    wire = digits(ids + rank * TOKENS, tag_columns)
    bf = wire.to(torch.bfloat16)
    fnuz = bf.to(torch.float8_e4m3fnuz)
    del wire
    scales = torch.ones((TOKENS, HIDDEN // 128), device=device, dtype=torch.float32)
    idx = routing(ids[:, None], rank, slots).contiguous()
    weight = torch.full((TOKENS, TOPK), 0.125, device=device, dtype=torch.float32)
    opts = dict(async_finish=True, allocate_on_comm_stream=True)

    def issue_dispatch():
        nr, nn, ne, membership, event = buffer.get_dispatch_layout(
            idx, EXPERTS, previous_event=EventOverlap(EventHandle()), **opts
        )
        return buffer.dispatch((fnuz, scales), topk_idx=idx, topk_weights=weight,
                               num_tokens_per_rank=nr, num_tokens_per_rdma_rank=nn,
                               num_tokens_per_expert=ne, is_token_in_rank=membership,
                               previous_event=event, **opts)

    def issue_combine(value, handle, probs=None):
        return buffer.combine(value, handle, topk_weights=probs,
                              previous_event=EventOverlap(EventHandle()), **opts)

    def issue_cached(handle):
        return buffer.dispatch(bf, handle=handle, previous_event=EventOverlap(EventHandle()), **opts)

    def wait(result):
        result[-1].current_stream_wait()
        return result

    (rx, rs), ridx, rw, counts, handle, _ = wait(issue_dispatch())
    torch.cuda.synchronize(device)
    if (rx.dtype != torch.float8_e4m3fnuz or rx.shape != (ROWS, HIDDEN) or not rx.is_contiguous()
            or rs.dtype != torch.float32 or rs.shape != (ROWS, HIDDEN // 128) or not rs.is_contiguous()
            or counts != [ROWS // (EXPERTS // WORLD)] * (EXPERTS // WORLD)
            or ridx.shape != (ROWS, TOPK) or rw.dtype != torch.float32 or rw.shape != ridx.shape):
        raise ValueError("native dispatch shape, dtype or expert counts differ")
    torch.testing.assert_close(rs, torch.ones_like(rs), rtol=0, atol=0)
    rx_bf = rx.to(torch.bfloat16)
    shifts = 1 << (4 * torch.arange(5, device=device, dtype=torch.int64))
    tags = (rx_bf[:, :5].to(torch.int64) * shifts).sum(dim=1)
    expected_tags = torch.cat([
        ids[(routing(ids[:, None], src, slots) // (EXPERTS // WORLD)).eq(rank).any(dim=1)]
        + src * TOKENS for src in range(WORLD)
    ])
    torch.testing.assert_close(tags.sort().values, expected_tags, rtol=0, atol=0)
    for start in range(0, ROWS, 4096):
        stop = min(start + 4096, ROWS)
        torch.testing.assert_close(rx_bf[start:stop], digits(tags[start:stop], tag_columns).to(bf.dtype),
                                   rtol=0, atol=0)
    expected_routing = routing((tags % TOKENS)[:, None], (tags // TOKENS)[:, None], slots)
    local_experts = EXPERTS // WORLD
    expected_indices = torch.where(expected_routing // local_experts == rank,
                                   expected_routing % local_experts, -1)
    torch.testing.assert_close(ridx, expected_indices.to(ridx.dtype), rtol=0, atol=0)
    torch.testing.assert_close(rw, (expected_indices >= 0).to(rw.dtype) * 0.125, rtol=0, atol=0)
    contribution = rx_bf * 0.125
    probability = (ridx >= 0).to(torch.float32) * 0.25
    combined, _, _ = wait(issue_combine(contribution, handle))
    cached, _, _, _, _, _ = wait(issue_cached(handle))
    reduced, dp, _ = wait(issue_combine(contribution, handle, probability))
    for actual, expected in ((combined, bf), (cached, rx_bf), (reduced, bf), (dp, weight * 2)):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    del rx, rs, rw, ridx, rx_bf, tags, expected_tags, expected_routing, expected_indices
    del contribution, probability, combined, cached, reduced, dp, handle

    # Constant downstream payloads isolate communication from casts/expert work.
    # Their row order does not depend on which sender the native forward dispatch serves first.
    payload = torch.full((ROWS, HIDDEN), 0.125, device=device, dtype=torch.bfloat16)
    backward_probs = torch.full((ROWS, TOPK), 0.25, device=device, dtype=torch.float32)

    def mixed(mark=lambda: None):
        # Wait on the consumer stream as in training; no host synchronization between legs.
        fwd = wait(issue_dispatch())
        mark()
        handle = fwd[4]
        wait(issue_combine(payload, handle))
        mark()
        wait(issue_cached(handle))
        mark()
        wait(issue_combine(payload, handle, backward_probs))
        mark()

    for _ in range(WARM):
        mixed()
    torch.cuda.synchronize(device)
    samples = []
    for _ in range(SAMPLES):
        dist.barrier()
        torch.cuda.synchronize(device)
        start = perf_counter_ns()
        mixed()
        torch.cuda.synchronize(device)
        samples.append((perf_counter_ns() - start) / 1e6)

    # Separate diagnostic: stream events after each consumer wait. Do not
    # instrument the mixed host-to-completion samples used to rank candidates.
    legs = []
    for _ in range(LEG_SAMPLES):
        dist.barrier()
        torch.cuda.synchronize(device)
        events = []

        def mark():
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            events.append(event)

        mark()
        mixed(mark)
        torch.cuda.synchronize(device)
        legs.append([a.elapsed_time(b) for a, b in zip(events[:-1], events[1:], strict=True)])
    return samples, legs


def run(sms, name, tag):
    """Execute one fresh-process component arm in the frozen Slurm step."""
    settings = json.loads(Path("/apertus/resolved.json").read_text())
    resources = settings["resources"]
    hosts = resources["nodelist"].split(",")
    host = socket.gethostname().split(".", 1)[0]
    rank, local = placement(os.environ, host, hosts)
    overrides, expected = choices(sms, name)
    if (settings["image"]["sha256"] != IMAGE or resources["nodes"] != 4 or resources["gpus_per_node"] != LOCAL
            or any(os.getenv(k) != v for k, v in PINNED_ENV.items())
            or (FIXED_DEFAULTS | set(TUPLE_ENV)).intersection(os.environ)):
        raise ValueError("unexpected image, topology or inherited override")
    os.environ.update(overrides, RANK=str(rank), WORLD_SIZE=str(WORLD), LOCAL_RANK=str(local),
                      LOCAL_WORLD_SIZE=str(LOCAL), MASTER_ADDR=hosts[0],
                      MASTER_PORT=str(20000 + (int(os.environ["SLURM_JOB_ID"]) +
                                               int(os.environ["SLURM_STEP_ID"])) % 20000))
    import torch
    import torch.distributed as dist
    from deep_ep import Buffer
    import deep_ep.buffer as wrapper
    import uccl.ep as extension

    if (hashlib.sha256(Path(wrapper.__file__).read_bytes()).hexdigest() != BUFFER_SHA256
            or hashlib.sha256(Path(extension.__file__).read_bytes()).hexdigest() != EXTENSION_SHA256):
        raise ValueError("unexpected installed UCCL implementation")
    if not torch.version.hip or torch.cuda.device_count() != LOCAL:
        raise ValueError("expected four visible AMD GPUs per node")
    torch.set_num_threads(1)
    torch.cuda.set_device(local)
    device = torch.device("cuda", local)
    target = torch.cuda.get_device_properties(device).gcnArchName
    if target.split(":")[0] != "gfx942":
        raise ValueError("expected MI300A gfx942")
    dist.init_process_group("nccl", device_id=device, timeout=timedelta(seconds=120))
    Buffer.set_num_sms(sms)
    configs = (Buffer.get_dispatch_config(WORLD), Buffer.get_combine_config(WORLD))
    effective = [[getattr(config, k) for k in FIELDS] for config in configs]
    sizes = [
        max(getattr(config, method)(2 * HIDDEN, WORLD) for config in configs)
        for method in ("get_nvl_buffer_size_hint", "get_rdma_buffer_size_hint")
    ]
    if effective != expected or min(sizes) <= 0:
        raise ValueError("unexpected normalized UCCL config or buffer hints")
    receipts = [None] * WORLD
    dist.all_gather_object(receipts, (host, local, effective, sizes))
    if receipts != [(hosts[i // LOCAL], i % LOCAL, effective, sizes) for i in range(WORLD)]:
        raise ValueError("rank config or topology disagreement")
    buffer = Buffer(dist.group.WORLD, *sizes, explicitly_destroy=True)
    if buffer.runtime.get_num_rdma_ranks() != WORLD // LOCAL or buffer.low_latency_mode:
        raise ValueError("not the expected normal-throughput EP16 path")
    stream = buffer.get_comm_stream()
    samples, legs = component(torch, dist, buffer, rank, device)

    # Tear down only after all work is complete; borrowed Torch stream survives.
    held = torch.ones(4096, device=device)
    held.record_stream(stream)
    torch.cuda.synchronize(device)
    dist.barrier()
    buffer.destroy()
    with torch.cuda.stream(stream):
        marker = torch.tensor([rank + 1], device=device)
    torch.cuda.current_stream().wait_stream(stream)
    dist.all_reduce(marker)
    if marker.item() != WORLD * (WORLD + 1) // 2 or not bool((held == 1).all()):
        raise ValueError("post-destroy stream/storage or RCCL check failed")
    torch.cuda.synchronize(device)
    dist.barrier()
    dist.destroy_process_group()
    write_json(Path.cwd() / f"ep-screen-rank-{rank}.json",
               dict(rank=rank, host=host, local=local, target=target, tag=tag, config=name,
                    sms=sms, effective=effective, sizes=sizes, status="passed",
                    legs=list(LEGS), samples_ms=samples, leg_diagnostic_ms=legs))


def summarize(rows):
    """Aggregate the maximum completion time across the 16 ranks for each trial sample."""
    if ([r["rank"] for r in rows] != list(range(WORLD))
            or any(r["status"] != "passed" or r["legs"] != list(LEGS)
                   or len(r["samples_ms"]) != SAMPLES
                   or any(not math.isfinite(x) or x <= 0 for x in r["samples_ms"]) for r in rows)):
        raise ValueError("incomplete or invalid EP16 timing receipts")
    if any(len(r["leg_diagnostic_ms"]) != LEG_SAMPLES
           or any(len(sample) != len(LEGS) or any(not math.isfinite(x) or x <= 0 for x in sample)
                  for sample in r["leg_diagnostic_ms"]) for r in rows):
        raise ValueError("incomplete or invalid EP16 leg diagnostics")
    timings = [max(values) for values in zip(*(r["samples_ms"] for r in rows), strict=True)]
    diagnostics = {name: [max(r["leg_diagnostic_ms"][i][j] for r in rows) for i in range(LEG_SAMPLES)]
                   for j, name in enumerate(LEGS)}
    return dict(samples_ms=timings, median_ms=median(timings),
                p90_ms=quantiles(timings, n=10, method="inclusive")[8],
                diagnostic_leg_samples_ms=diagnostics)


def verify(directory):
    """Check complete trials and use both baseline medians as a noise bracket."""
    frozen = json.loads((directory / "resolved.json").read_text())
    commands = frozen["procedure"]["commands"]
    hosts = frozen["resources"]["nodelist"].split(",")
    result = json.loads((directory / "result.json").read_text())
    if result["status"] != "passed" or [r["argv"] for r in result["commands"]] != commands:
        raise ValueError("incomplete command sequence")
    trials = {}
    for step, command in enumerate(commands):
        sms, config, tag = command[-3:]
        sms = int(sms)
        _, effective = choices(sms, config)
        root = directory / "output" / str(step)
        rows = [json.loads((root / f"ep-screen-rank-{i}.json").read_text()) for i in range(WORLD)]
        for i, row in enumerate(rows):
            if ((row["host"], row["local"], row["tag"], row["config"], row["sms"], row["effective"])
                    != (hosts[i // LOCAL], i % LOCAL, tag, config, sms, effective)
                    or not row["target"].startswith("gfx942")
                    or row["sizes"] != rows[0]["sizes"]
                    or "UCCL_EP_TRANSPORT=cxi initialized" not in (root / f"rank-{i}.log").read_text()):
                raise ValueError(f"invalid frozen config or missing CXI receipt: {tag}/{i}")
        if tag in trials:
            raise ValueError("duplicate trial tag")
        trials[tag] = dict(sms=sms, config=config, effective=effective, sizes=rows[0]["sizes"],
                           **summarize(rows))
    first, last = trials["stock-before"], trials["stock-after"]
    if first["config"] != "stock" or last["config"] != "stock" or first["sms"] != last["sms"]:
        raise ValueError("inconsistent stock brackets")
    a, b = first["median_ms"], last["median_ms"]
    noise = abs(a - b)
    promising = [tag for tag, trial in trials.items() if not tag.startswith("stock-")
                 and min(a, b) - trial["median_ms"] > noise]
    return dict(trials=trials, stock_drift_ms=noise, promising=promising,
                scope="wire-only screen; requires fresh confirmation and cannot predict overlap")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["run", sms, config, tag]:
            with tempfile.TemporaryDirectory(prefix="apertus-ep-screen-", dir="/dev/shm") as tmp:
                os.environ.update(TMPDIR=tmp, XDG_CACHE_HOME=tmp)
                run(int(sms), config, tag)
        case ["verify", directory]:
            print(json.dumps(verify(Path(directory)), indent=2))
        case _:
            raise SystemExit("expected run <sms> <config> <tag> or verify <run-directory>")
