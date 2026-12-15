"""Warm full-head comparison of stock loss replay and saved CE row statistics."""

import json
import math
import os
from pathlib import Path
import runpy
import socket
from statistics import median
import sys
from time import perf_counter_ns


SHAPE = (4096, 2, 3584, 200064)  # sequence, batch, hidden width, padded vocabulary
CHUNK, SEED, PAIRS = 512, 1729, 12
STOCK, STATS = "stock_replay", "saved_stats"
STATS_BYTES = 3 * SHAPE[0] * SHAPE[1] * 4
COMMIT = "da176f7e69dbe85f3c8da92a352aa7e619521e71"
TUNED_GEMMS = {
    ("GemmTunableOp_BFloat16_TN", "tn_200064_512_3584_ld_3584_3584_200064"): "Gemm_Rocblas_-621291560",
    ("GemmTunableOp_BFloat16_NN", "nn_3584_512_200064_ld_3584_200064_3584"): "Gemm_Hipblaslt_76348",
    ("GemmTunableOp_BFloat16_NT", "nt_3584_8192_512_ld_3584_200064_3584"): "Gemm_Rocblas_-621292195",
    ("GemmTunableOp_BFloat16_NT", "nt_3584_3456_512_ld_3584_200064_3584"): "Gemm_Rocblas_-621292195",
}


def pair_order(pair):
    """Counterbalance arm order without changing inputs."""
    return (STOCK, STATS) if pair % 2 == 0 else (STATS, STOCK)


def summarize(samples):
    """Reduce all matched timing samples; missing or invalid seconds are not dropped."""
    order = [(pair, arm) for pair in range(PAIRS) for arm in pair_order(pair)]
    if [(row["pair"], row["arm"]) for row in samples] != order:
        raise ValueError("missing or reordered head timing samples")
    summary = {}
    for key in ("event_ms", "wall_ms"):
        values = {arm: [row[key] for row in samples if row["arm"] == arm] for arm in (STOCK, STATS)}
        if not all(math.isfinite(ms) and ms > 0 for arm in values.values() for ms in arm):
            raise ValueError(f"invalid {key} sample")
        ratios = [old / new for old, new in zip(values[STOCK], values[STATS], strict=True)]
        summary[key] = dict(
            arms={arm: dict(median=median(ms), min=min(ms), max=max(ms)) for arm, ms in values.items()},
            paired_speedup=median(ratios),
            candidate_faster_pairs=sum(value > 1 for value in ratios),
        )
    return summary


def configure_tuning(torch):
    """Assert the pinned TunableOp entries loaded; do not tune or write results."""
    tunable = torch.cuda.tunable
    if not tunable.is_enabled() or tunable.tuning_is_enabled():
        raise ValueError("expected load-only TunableOp")
    filename = os.environ["PYTORCH_TUNABLEOP_FILENAME"].replace("%d", "0")
    if not tunable.read_file(filename):
        raise ValueError("pinned TunableOp CSV did not load")
    loaded = {(entry[0], entry[1]): entry[2] for entry in tunable.get_results()}
    if any(loaded.get(key) != solution for key, solution in TUNED_GEMMS.items()):
        raise ValueError("loaded TunableOp entries differ from the tuned Chonk head")
    return [{"operator": key[0], "shape": key[1], "solution": value} for key, value in TUNED_GEMMS.items()]


def benchmark(torch, dist, source, qualification, report):
    """Compare correctness, memory and full forward/backward on the same input tensors."""
    from torch._dynamo.utils import counters
    from megatron.core.fusions.fused_cross_entropy import fused_vocab_parallel_cross_entropy
    from megatron.core.models.gpt.chunked_lm_head import chunked_lm_head_loss

    cuda = torch.cuda
    device = torch.device("cuda:0")
    seq, batch, width, vocab = SHAPE
    rng = torch.Generator(device=device).manual_seed(SEED)
    x = torch.empty((seq, batch, width), dtype=torch.bfloat16, device=device).normal_(0, 0.25, generator=rng)
    w = torch.empty((vocab, width), dtype=torch.bfloat16, device=device).normal_(0, 0.0167, generator=rng)
    x.requires_grad_()
    w.requires_grad_()
    labels = torch.randint(vocab, (batch, seq), device=device, generator=rng)
    labels[0, 0], labels[-1, -1] = 0, vocab - 1
    upstream = torch.randn((batch, seq), device=device, generator=rng) / (batch * seq)
    upstream[:, ::7] = 0

    def loss_fn(target, logits):
        # Match GPTModel.compute_language_model_loss for native fused TP1 CE.
        return fused_vocab_parallel_cross_entropy(logits, target.t().contiguous(), dist.group.WORLD).t().contiguous()

    def execute(arm):
        loss = chunked_lm_head_loss(x, w, labels, loss_fn, CHUNK, save_ce_stats=arm == STATS)
        return loss.detach(), *torch.autograd.grad(loss, (x, w), upstream)

    print("Checking dominant-target and zero/non-unit upstream gradient cases", flush=True)
    qual = runpy.run_path(str(source / qualification))
    qual["check_saved_ce_gradient"](device)

    with torch.no_grad():
        for start in range(0, seq, CHUNK // batch):
            block = x[start:start + CHUNK // batch]
            forward_logits = block.matmul(w.t())
            replay_logits = block.matmul(w.t())
            if not torch.equal(forward_logits, replay_logits):
                raise ValueError(f"BF16 projection replay differs for chunk starting at row {start}")
            del forward_logits, replay_logits
    report["projection_replay_bitwise"] = True

    def parity():
        print("Checking full-shape loss, dgrad and wgrad before timing", flush=True)
        stock = execute(STOCK)
        candidate = execute(STATS)
        cuda.synchronize()
        limits = qual["LIMITS"]
        result = dict(loss_abs=(candidate[0] - stock[0]).abs().max().item())
        for name, actual, expected in zip(("dx", "dw"), candidate[1:], stock[1:], strict=True):
            result[name] = qual["errors"](actual, expected)
        if (not math.isfinite(result["loss_abs"]) or result["loss_abs"] > limits["loss_abs"]
                or any(seen > bound for key in ("dx", "dw")
                       for seen, bound in zip(result[key], limits[key], strict=True))):
            report["numerics"] = result
            raise ValueError("full-head saved-stats numerical check failed")
        return result

    # Each full-shape correctness run and a separate ABBA warm-up compile the
    # exact workloads before timing. Private compiler caches are not published.
    report["numerics"] = parity()
    for arm in (STOCK, STATS, STATS, STOCK):
        execute(arm)
        cuda.synchronize()
    warmed_graphs = counters["stats"]["unique_graphs"]
    if warmed_graphs <= 0:
        raise ValueError("no compiled kernels observed during priming")

    # Observe allocated peaks separately. Reserved bytes reflect cached blocks,
    # and are reported as endpoints, not as an estimate of live memory.
    for arm in (STOCK, STATS):
        cuda.synchronize()
        before = cuda.memory_allocated()
        cuda.reset_peak_memory_stats()
        result = execute(arm)
        cuda.synchronize()
        report["memory"][arm] = dict(
            allocated_before=before,
            allocated_peak_delta=cuda.max_memory_allocated() - before,
            reserved_at_completion=cuda.memory_reserved(),
        )
        del result
    if report["memory"][STOCK]["allocated_before"] != report["memory"][STATS]["allocated_before"]:
        raise ValueError("memory arms did not start with the same live allocation")
    report["peak_delta_change_bytes"] = (
        report["memory"][STATS]["allocated_peak_delta"] - report["memory"][STOCK]["allocated_peak_delta"]
    )
    report["within_stats_memory_allowance"] = report["peak_delta_change_bytes"] <= STATS_BYTES

    print("Measuring 12 warm pairs of full forward plus backward", flush=True)
    start, finish = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    start.record()
    finish.record()
    finish.synchronize()
    for pair in range(PAIRS):
        for arm in pair_order(pair):
            cuda.synchronize()
            begin = perf_counter_ns()
            start.record()
            result = execute(arm)
            finish.record()
            finish.synchronize()
            wall_ms = (perf_counter_ns() - begin) / 1e6
            event_ms = start.elapsed_time(finish)
            if not math.isfinite(event_ms):
                raise ValueError(f"invalid event time: {event_ms!r}")
            report["samples"].append(dict(pair=pair, arm=arm, event_ms=event_ms, wall_ms=wall_ms))
            del result
    report["compiled_graphs"] = dict(after_priming=warmed_graphs, after_measurement=counters["stats"]["unique_graphs"])
    if counters["stats"]["unique_graphs"] != warmed_graphs:
        raise ValueError("a new graph compiled after warm-up; do not interpret timing")
    report["timing"] = summarize(report["samples"])
    if not report["within_stats_memory_allowance"]:
        raise ValueError("candidate increased peak allocated memory beyond retained row statistics")


def check(run):
    """Validate the retained benchmark evidence without touching the GPU."""
    from apertus_amd.artifacts import sha256, write_json

    output = run / "output"
    path = output / "ce-stats-benchmark.json"
    report = json.loads(path.read_text())
    rank = json.loads((output / "rank-0.json").read_text())
    settings = json.loads((run / "resolved.json").read_text())
    graphs = report["compiled_graphs"]
    if (report["status"] != "passed" or report["commit"] != settings["source"]["commit"] or report["commit"] != COMMIT
            or report["shape"] != list(SHAPE) or report["token_chunk"] != CHUNK
            or report["job_id"] != settings["launch"]["job_id"]
            or report["arch"] != rank["target"] or rank["rank"] != 0 or rank["gpu"] != "AMD Instinct MI300A"
            or not report["projection_replay_bitwise"] or not report["within_stats_memory_allowance"]
            or report["peak_delta_change_bytes"] > STATS_BYTES or report["stats_bytes"] != STATS_BYTES
            or graphs["after_priming"] <= 0 or graphs["after_priming"] != graphs["after_measurement"]
            or report["verified_imports"] <= 0
            or report["timing"] != summarize(report["samples"])):
        raise ValueError("saved-CE-statistics benchmark receipt did not verify")
    write_json(output / "checks.json", {"status": "passed", "benchmark": path.name, "sha256": sha256(path),
                                        "samples": len(report["samples"]), "step_id": report["step_id"]})


def run_benchmark(output, source, qualification):
    """Use the verified signed source and pinned image; always retain measured evidence."""
    import torch
    import torch.distributed as dist
    from apertus_amd.artifacts import sha256
    from apertus_amd.entrypoint import verify_imports

    source = source.resolve()
    manifest = json.loads(Path("/apertus/source/manifest.json").read_text())
    if (manifest["selection"]["commit"] != COMMIT
            or sha256(source / qualification) != manifest["files"][qualification]):
        raise ValueError("unexpected benchmark source or invocation")
    if (torch.__version__, torch.version.hip, torch.version.git_version) != (
        "2.14.0+rocm10.1.0", "7.16.26385", "11ef10939935619f2c723ba326e3808a750a924e"
    ):
        raise ValueError("unexpected Torch or HIP build")
    if torch.cuda.device_count() != 1 or os.environ["WORLD_SIZE"] != "1":
        raise ValueError("one rank on exactly one visible MI300A is required")
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != "AMD Instinct MI300A" or gpu.gcnArchName.split(":")[0] != "gfx942":
        raise ValueError("unexpected accelerator")
    report = dict(status="running", shape=SHAPE, token_chunk=CHUNK, seed=SEED,
                  job_id=os.environ["SLURM_JOB_ID"], step_id=os.environ["SLURM_STEP_ID"], host=socket.gethostname(),
                  commit=COMMIT, arch=gpu.gcnArchName, stats_bytes=STATS_BYTES, samples=[], memory={})
    try:
        report["tunableop_entries"] = configure_tuning(torch)
        dist.init_process_group("nccl", rank=0, world_size=1)
        try:
            benchmark(torch, dist, source, qualification, report)
        finally:
            report["verified_imports"] = verify_imports(source, manifest["files"])
            dist.destroy_process_group()
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        with (output / "ce-stats-benchmark.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["train", output, source, qualification]:
            run_benchmark(Path(output), Path(source), qualification)
        case ["check", run]:
            check(Path(run))
        case _:
            raise SystemExit("usage: validation.py train OUTPUT SOURCE QUALIFICATION | check RUN")
