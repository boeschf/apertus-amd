"""Qualify and benchmark in-place FP32 wgrad on Torch-owned buffers and streams."""

import ctypes
import json
import math
import os
from pathlib import Path
import runpy
import socket
from statistics import median
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns


M, K, V, TILE = 3584, 512, 200064, 8192
TAIL = V % TILE
IDS = {
    TILE: (95986, 95980, 95990, 95983, 95984, 95982, 95981, 95991),
    TAIL: (96164, 96554, 96387, 96541, 96165, 96169, 96167, 96364),
}
TESTS = ("zero", "nonzero_cancellation")
RTOL = ATOL = 2e-5
COMMIT = "da176f7e69dbe85f3c8da92a352aa7e619521e71"
HEAD = "megatron/core/models/gpt/chunked_lm_head.py"
SHAPE = (4096, 2, M, V)
STOCK, FUSED = "gemm_plus_add", "fp32_inplace"
TILE_PAIRS, TILE_CALLS, HEAD_PAIRS = 4, 8, 12
STOCK_LINE = "                    dw[lo:hi].add_(dlogits[:, lo:hi].t().matmul(x))"
FUSED_LINE = "                    _benchmark_wgrad(dw, dlogits, x, lo, hi)"
TUNED = {
    ("GemmTunableOp_BFloat16_TN", "tn_200064_512_3584_ld_3584_3584_200064"): "Gemm_Rocblas_-621291560",
    ("GemmTunableOp_BFloat16_NN", "nn_3584_512_200064_ld_3584_200064_3584"): "Gemm_Hipblaslt_76348",
    ("GemmTunableOp_BFloat16_NT", "nt_3584_8192_512_ld_3584_200064_3584"): "Gemm_Rocblas_-621292195",
    ("GemmTunableOp_BFloat16_NT", "nt_3584_3456_512_ld_3584_200064_3584"): "Gemm_Rocblas_-621292195",
}

NATIVE = r"""
#include <cstdio>
#include <cstring>
#include <iostream>
#include <memory>
#include <vector>
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt-version.h>

static_assert(HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR == 4
              && HIPBLASLT_VERSION_PATCH == 1);
static constexpr float one = 1.f;

struct Wgrad {
    hipblasLtHandle_t handle{};
    hipblasLtMatmulDesc_t desc{};
    hipblasLtMatrixLayout_t a{}, b{}, cd{};
    hipblasLtMatmulAlgo_t algo{};
    ~Wgrad() {
        if (cd) hipblasLtMatrixLayoutDestroy(cd);
        if (b) hipblasLtMatrixLayoutDestroy(b);
        if (a) hipblasLtMatrixLayoutDestroy(a);
        if (desc) hipblasLtMatmulDescDestroy(desc);
        if (handle) hipblasLtDestroy(handle);
    }
};

#define LT(expr) do { auto s = (expr); if (s != HIPBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s failed: %d\n", #expr, int(s)); return int(s); } } while (0)

extern "C" int wgrad_create(int n, int id, void** out) {
    constexpr int m = 3584, k = 512, vocab = 200064;
    if (n != 8192 && n != 3456) return -1;
    auto p = std::make_unique<Wgrad>();
    LT(hipblasLtCreate(&p->handle));
    int version = 0;
    char revision[128]{};
    LT(hipblasLtGetVersion(p->handle, &version));
    LT(hipblasLtGetGitRevision(p->handle, revision));
    if (version != 100401 || std::strncmp(revision, "39d8d603", 8) != 0) return -2;
    LT(hipblasLtMatmulDescCreate(&p->desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t na = HIPBLAS_OP_N, tb = HIPBLAS_OP_T;
    LT(hipblasLtMatmulDescSetAttribute(p->desc, HIPBLASLT_MATMUL_DESC_TRANSA, &na, sizeof(na)));
    LT(hipblasLtMatmulDescSetAttribute(p->desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof(tb)));
    LT(hipblasLtMatrixLayoutCreate(&p->a, HIP_R_16BF, m, k, m));
    LT(hipblasLtMatrixLayoutCreate(&p->b, HIP_R_16BF, n, k, vocab));
    LT(hipblasLtMatrixLayoutCreate(&p->cd, HIP_R_32F, m, n, m));
    std::vector<hipblasLtMatmulHeuristicResult_t> result;
    std::vector<int> request{id};
    LT(hipblaslt_ext::getAlgosFromIndex(p->handle, request, result));
    if (result.size() != 1) return -3;
    p->algo = result.front().algo;
    size_t bytes = 0;
    LT(hipblaslt_ext::matmulIsAlgoSupported(p->handle, p->desc, &one, p->a, p->b,
                                          &one, p->cd, p->cd, p->algo, bytes));
    if (bytes || hipblaslt_ext::getIndexFromAlgo(p->algo) != id) return -4;
    std::cout << "WGRAD native " << n << ' ' << id << ' '
              << hipblaslt_ext::getKernelNameFromAlgo(p->handle, p->algo) << std::endl;
    *out = p.release();
    return 0;
}

extern "C" int wgrad_add(Wgrad* p, const void* x, const void* dy, void* dw, hipStream_t stream) {
    LT(hipblasLtMatmul(p->handle, p->desc, &one, x, p->a, dy, p->b, &one,
                     dw, p->cd, dw, p->cd, &p->algo, nullptr, 0, stream));
    return 0;
}

extern "C" void wgrad_destroy(Wgrad* p) { delete p; }
"""


def compile_bridge(directory):
    """Build a small host bridge against the same SDK as the support query."""
    root = Path("/opt/venv/lib/python3.12/site-packages")
    sdk, libs = root / "_rocm_sdk_devel", root / "_rocm_sdk_libraries/lib"
    source, library = directory / "bridge.cpp", directory / "bridge.so"
    source.write_text(NATIVE)
    env = dict(os.environ, TMPDIR=str(directory))
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(libs), str(sdk / "lib"), env.get("LD_LIBRARY_PATH"))))
    subprocess.run(["/opt/venv/bin/hipcc", "-std=c++17", "-O2", "-fPIC", "-shared",
                    str(source), f"-I{sdk / 'include'}", f"-L{libs}", f"-L{sdk / 'lib'}",
                    f"-Wl,-rpath,{libs}", "-lhipblaslt", "-o", str(library)],
                   env=env, check=True, timeout=75)
    linkage = subprocess.check_output(["ldd", str(library)], text=True, env=env, timeout=10)
    if not any(line.split()[:3] == ["libhipblaslt.so.1", "=>", str(libs / "libhipblaslt.so.1")]
               for line in linkage.splitlines()):
        raise ValueError("unexpected hipBLASLt linkage")
    bridge = ctypes.CDLL(str(library))
    p, i = ctypes.c_void_p, ctypes.c_int
    bridge.wgrad_create.argtypes = [i, i, ctypes.POINTER(p)]
    bridge.wgrad_create.restype = i
    bridge.wgrad_add.argtypes = [p, p, p, p, p]
    bridge.wgrad_add.restype = i
    bridge.wgrad_destroy.argtypes = [p]
    bridge.wgrad_destroy.restype = None
    return bridge


def cases(mode):
    """Exercise sixteen contributions; the second case has cancellation and nonzero C."""
    if mode == "zero":
        return 0.0, tuple((i % 4, i % 2) for i in range(16))
    if mode == "nonzero_cancellation":
        return 0.125, tuple(pair for i in range(8) for pair in ((i % 4, i % 2), (i % 4 + 4, i % 2)))
    raise ValueError("unknown wgrad test case")


def exact_views(x, dy, dw, lo):
    """Use the true leading dimensions and reject misaligned or out-of-range views."""
    if lo not in range(0, V, TILE):
        raise ValueError("incorrect vocabulary tile offset")
    hi = min(lo + TILE, V)
    b, c = dy[:, lo:hi], dw[lo:hi]
    if (x.shape != (K, M) or x.stride() != (M, 1) or dy.shape != (K, V)
        or b.stride() != (V, 1) or c.shape != (hi - lo, M) or c.stride() != (M, 1)
        or any(t.data_ptr() % 16 for t in (x, b, c))):
        raise ValueError("incorrect native matrix layout or pointer alignment")
    return b, c


def error(torch, value, reference):
    """Measure full-matrix (or FP64 spot) error and the fixed element gate."""
    delta = (value - reference).abs()
    within = torch.isfinite(value) & (delta <= (ATOL + RTOL * reference.abs()))
    maximum, l2 = delta.max().item(), torch.linalg.vector_norm(delta).item()
    return dict(max_abs=maximum if math.isfinite(maximum) else None,
                l2=l2 if math.isfinite(l2) else None, outside=(~within).sum().item(), entries=value.numel())


def reference(torch, xs, ds, lo, width, initial, steps):
    """Build tiled FP32 and independent FP64-spot references and the legacy result."""
    end = lo + width
    old = torch.full((width, M), initial, dtype=torch.float32, device="cuda")
    expected = torch.empty_like(old)
    for start in range(lo, end, 512):
        stop = min(start + 512, end)
        dst = expected[start - lo:stop - lo].fill_(initial)
        for xi, di in steps:
            dst.addmm_(ds[di][:, start:stop].T.float(), xs[xi].float())
    for xi, di in steps:
        old.add_(ds[di][:, lo:end].T.matmul(xs[xi]))

    rows = torch.arange(17, device="cuda") * ((width - 1) // 16)
    cols = torch.arange(17, device="cuda") * ((M - 1) // 16)
    precise = torch.full((17, 17), initial, dtype=torch.float64, device="cuda")
    for xi, di in steps:
        precise.addmm_(ds[di].index_select(1, rows + lo).T.double(),
                       xs[xi].index_select(1, cols).double())
    return expected, precise, rows, cols, error(torch, old, expected), error(
        torch, old[rows[:, None], cols].double(), precise)


def run_cases(torch, bridge, stream, journal):
    """Try each evidence-backed ID and retain all numerical results, including failures."""
    xs = list(torch.randn((4, K, M), dtype=torch.bfloat16, device="cuda").unbind())
    xs += [-x for x in xs]
    ds = [torch.randn((K, V), dtype=torch.bfloat16, device="cuda").mul_(1 / 64) for _ in range(2)]
    dw = torch.empty((V, M), dtype=torch.float32, device="cuda")
    for lo in range(0, V, TILE):
        exact_views(xs[0], ds[0], dw, lo)
    reports = []
    for width, lo in ((TILE, TILE), (TAIL, V - TAIL)):
        for mode in TESTS:
            initial, steps = cases(mode)
            expected, precise, rows, cols, old, old_spot = reference(torch, xs, ds, lo, width, initial, steps)
            for alg in IDS[width]:
                handle = ctypes.c_void_p()
                report = dict(width=width, lo=lo, mode=mode, id=alg, launches=0, workspace_bytes=0)
                status = bridge.wgrad_create(width, alg, ctypes.byref(handle))
                try:
                    if status:
                        raise ValueError(f"cannot recreate zero-workspace algorithm: {status}")
                    if lo:
                        dw[lo - 1].fill_(13)
                    if lo + width < V:
                        dw[lo + width].fill_(-17)
                    dw[lo:lo + width].fill_(initial)
                    for xi, di in steps:
                        b, c = exact_views(xs[xi], ds[di], dw, lo)
                        status = bridge.wgrad_add(handle, xs[xi].data_ptr(), b.data_ptr(), c.data_ptr(),
                                                  stream.cuda_stream)
                        if status:
                            raise ValueError(f"aliased wgrad launch failed: {status}")
                        report["launches"] += 1
                    stream.synchronize()
                    final = c.to(torch.bfloat16)
                    cast_reference = expected.to(torch.bfloat16)
                    full_error = error(torch, c, expected)
                    spot_error = error(torch, c[rows[:, None], cols].double(), precise)
                    result32, rounded32 = final.float(), cast_reference.float()
                    cast_error = (result32 - rounded32).abs()
                    cast_max = cast_error.max().item()
                    # Small FP32 differences can cross a BF16 rounding threshold.
                    cast_ok = bool((torch.isfinite(final)
                                   & (cast_error <= (rounded32.abs() / 128 + ATOL))).all())
                    guards = bool((dw[lo - 1] == 13).all()) and (
                        lo + width == V or bool((dw[lo + width] == -17).all())
                    )
                    report.update(fp32=full_error, fp64_spot=spot_error, legacy_fp32=old, legacy_fp64_spot=old_spot,
                                  bf16_return_max_abs_vs_rounded_fp32=cast_max if math.isfinite(cast_max) else None,
                                  bf16_return_within_rounding_bound=cast_ok,
                                  guard_rows_intact=guards, passed=(not full_error["outside"] and
                                  not spot_error["outside"] and guards and cast_ok))
                    del final, cast_reference, result32, rounded32, cast_error
                except ValueError as exc:
                    report.update(passed=False, error=str(exc))
                finally:
                    if handle:
                        # The host-side descriptor must outlive any enqueued work.
                        stream.synchronize()
                        bridge.wgrad_destroy(handle)
                reports.append(report)
                journal.write(json.dumps(report) + "\n")
                journal.flush()
            del expected, precise, rows, cols
    return reports


def make_report(reports):
    """Require complete, independently eligible candidates for full tile and tail."""
    expected = {(w, a, mode) for w, algorithms in IDS.items() for a in algorithms for mode in TESTS}
    actual = {(r["width"], r["id"], r["mode"]) for r in reports}
    if len(reports) != len(expected) or actual != expected:
        raise ValueError("incomplete or duplicate alias checks")
    eligible = {w: [a for a in ids if all(r["passed"] and r["launches"] == 16
                for r in reports if r["width"] == w and r["id"] == a)] for w, ids in IDS.items()}
    return dict(status="passed" if all(eligible.values()) else "failed", eligible=eligible, checks=reports)


def run_alias():
    """Run correctness only; no training, performance timing, or cache publication."""
    import torch

    if (torch.__version__, torch.version.hip, torch.version.git_version) != (
        "2.14.0+rocm10.1.0", "7.16.26385", "11ef10939935619f2c723ba326e3808a750a924e"
    ) or torch.cuda.device_count() != 1:
        raise ValueError("requires pinned Torch/HIP and one GPU")
    props = torch.cuda.get_device_properties(0)
    if props.name != "AMD Instinct MI300A" or not props.gcnArchName.startswith("gfx942:"):
        raise ValueError("requires one visible MI300A")
    torch.set_float32_matmul_precision("highest")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261215)
    stream = torch.cuda.Stream()
    with TemporaryDirectory(prefix=f"chonk-wgrad-alias-{os.environ['SLURM_JOB_ID']}-", dir="/dev/shm") as tmp:
        bridge = compile_bridge(Path(tmp))
        with torch.cuda.stream(stream), torch.no_grad(), Path("wgrad-alias-checks.jsonl").open("x") as journal:
            reports = run_cases(torch, bridge, stream, journal)
    report = make_report(reports)
    report.update(host=socket.gethostname(), architecture=props.gcnArchName,
                  job_id=os.environ["SLURM_JOB_ID"], step_id=os.environ["SLURM_STEP_ID"],
                  non_default_stream=True, numerical_gate=dict(atol=ATOL, rtol=RTOL), timings=0)
    with Path("wgrad-alias-checks.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    if report["status"] != "passed":
        raise ValueError("no in-place wgrad candidate passed for one or both tile sizes")


def candidate_source(source):
    """Change one exact statement, in memory only, leaving saved CE and the gradients' ABI in place."""
    lines = source.splitlines(keepends=True)
    if lines.count(STOCK_LINE + "\n") != 1 or any("_benchmark_wgrad" in line for line in lines):
        raise ValueError("unexpected saved-CE head source")
    lines[lines.index(STOCK_LINE + "\n")] = FUSED_LINE + "\n"
    return "".join(lines)


def pair_order(pair):
    """Balance control-first and candidate-first order."""
    return (STOCK, FUSED) if pair % 2 == 0 else (FUSED, STOCK)


def paired_summary(samples, pairs):
    """Require every pair and report a median paired time reduction, not a ratio of medians."""
    if [(r["pair"], r["arm"]) for r in samples] != [(p, a) for p in range(pairs) for a in pair_order(p)]:
        raise ValueError("missing, reordered, or excess timing samples")
    summary = {}
    for key in ("event_ms", "wall_ms"):
        base, fused = ([r[key] for r in samples if r["arm"] == a] for a in (STOCK, FUSED))
        if not all(math.isfinite(ms) and ms > 0 for ms in base + fused):
            raise ValueError("invalid timing sample")
        ratios = [b / a for a, b in zip(base, fused, strict=True)]
        summary[key] = dict(control_median_ms=median(base), candidate_median_ms=median(fused),
                            paired_reduction_pct=100 * (1 - median(ratios)),
                            wins=sum(ratio < 1 for ratio in ratios))
    return summary


def choose_tiles(tiles):
    """Choose the strongest paired GPU result and preserve separate full/tail choices."""
    if set(tiles) != {str(n) for n in IDS}:
        raise ValueError("missing tile size")
    winners = {}
    for n, ids in IDS.items():
        entries = tiles[str(n)]
        if set(entries) != {str(i) for i in ids}:
            raise ValueError("incomplete timing shortlist")
        if any(r["calls"] != TILE_CALLS for rows in entries.values() for r in rows):
            raise ValueError("unequal tile timing batches")
        summaries = {i: paired_summary(entries[str(i)], TILE_PAIRS)["event_ms"] for i in ids}
        winners[str(n)] = max(ids, key=lambda i: (summaries[i]["paired_reduction_pct"], -i))
    return winners


def eligible(summary, memory):
    """Apply the predeclared whole-head event-time and warmed-memory gates."""
    if set(memory) != {STOCK, FUSED} or memory[FUSED]["before"] != memory[STOCK]["before"]:
        raise ValueError("unmatched live allocations")
    for row in memory.values():
        if not 0 <= row["before"] <= row["peak"] or min(row["hip_free_before"], row["hip_free_after"]) <= 0:
            raise ValueError("invalid memory receipt")
    event = summary["event_ms"]
    return (event["paired_reduction_pct"] >= 3.0 and event["wins"] >= 10
            and memory[FUSED]["peak"] <= memory[STOCK]["peak"])


def timed(cuda, fn):
    """Time only the operation, including dispatch gaps, on the current Torch stream."""
    start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
    cuda.synchronize()
    wall_start = perf_counter_ns()
    start.record()
    result = fn()
    end.record()
    end.synchronize()
    times = dict(event_ms=start.elapsed_time(end), wall_ms=(perf_counter_ns() - wall_start) / 1e6)
    del result
    return times


def add_tile(torch, bridge, handles, dw, dy, x, lo, hi):
    """Launch on the caller's stream and preserve the original aliased storage."""
    b, c = exact_views(x, dy, dw, lo)
    stream = torch.cuda.current_stream().cuda_stream
    if hi - lo != c.shape[0] or bridge.wgrad_add(
        handles[c.shape[0]], x.data_ptr(), b.data_ptr(), c.data_ptr(), stream
    ):
        raise ValueError("in-place tile launch failed")


def tile_screen(torch, bridge, handles, tiles, keep):
    """Compare all qualified algorithms before selecting a full-head candidate."""
    cuda = torch.cuda
    rng = torch.Generator(device="cuda").manual_seed(31415)
    x = torch.empty((K, M), device="cuda", dtype=torch.bfloat16).normal_(0, 0.25, generator=rng)
    dy = torch.empty((K, V), device="cuda", dtype=torch.bfloat16).normal_(0, 0.015625, generator=rng)
    dw = torch.zeros((V, M), device="cuda", dtype=torch.float32)
    for n, ids in IDS.items():
        # Distinct full tiles avoid timing only a hot C tile. The tail has one actual offset.
        offsets = list(range(0, TILE_CALLS * TILE, TILE)) if n == TILE else [V - TAIL] * TILE_CALLS
        entries = tiles[str(n)] = {str(i): [] for i in ids}

        def stock(i):
            for lo in offsets:
                dw[lo:lo + n].add_(dy[:, lo:lo + n].t().matmul(x))

        def fused(i):
            chosen = {n: handles[n, i]}
            for lo in offsets:
                add_tile(torch, bridge, chosen, dw, dy, x, lo, lo + n)

        for i in ids:
            stock(i)
            fused(i)
        cuda.synchronize()
        for pair in range(TILE_PAIRS):
            for i in (ids if pair % 2 == 0 else ids[::-1]):
                for arm in pair_order(pair):
                    # Do not include reset in either arm; every arm reads identically initialized C.
                    for lo in set(offsets):
                        dw[lo:lo + n].fill_(0.125)
                    fn = stock if arm == STOCK else fused
                    row = dict(pair=pair, arm=arm, calls=TILE_CALLS, **timed(cuda, lambda: fn(i)))
                    entries[str(i)].append(row)
                    keep(dict(stage="tile", n=n, algorithm=i, **row))


def head_screen(torch, source, qualification, bridge, handles, report, keep):
    """Time the original saved-CE head against its one-line benchmark variant."""
    from torch._dynamo.utils import counters
    from megatron.core.models.gpt import chunked_lm_head as head

    cuda = torch.cuda
    native = {int(n): handles[int(n), i] for n, i in report["winners"].items()}

    def accumulate(dw, dy, x, lo, hi):
        add_tile(torch, bridge, native, dw, dy, x, lo, hi)

    path = source / HEAD
    scope = dict(head.__dict__, _benchmark_wgrad=accumulate)
    exec(compile(candidate_source(path.read_text()), str(path), "exec"), scope)
    heads = {STOCK: head.chunked_lm_head_loss, FUSED: scope["chunked_lm_head_loss"]}
    rng = torch.Generator(device="cuda").manual_seed(1729)
    seq, batch, hidden, vocab = SHAPE
    x = torch.empty((seq, batch, hidden), device="cuda", dtype=torch.bfloat16).normal_(0, 0.25, generator=rng)
    w = torch.empty((vocab, hidden), device="cuda", dtype=torch.bfloat16).normal_(0, 0.0167, generator=rng)
    x.requires_grad_()
    w.requires_grad_()
    y = torch.randint(vocab, (batch, seq), device="cuda", generator=rng)
    y[0, 0], y[-1, -1] = 0, vocab - 1
    upstream = torch.randn((batch, seq), device="cuda", generator=rng) / (batch * seq)
    upstream[:, ::7] = 0

    def unexpected_replay(*args):
        raise ValueError("saved-CE head attempted to use legacy loss replay")

    def execute_head(arm):
        loss = heads[arm](x, w, y, unexpected_replay, K, save_ce_stats=True)
        return loss.detach(), *torch.autograd.grad(loss, (x, w), upstream)

    qual = runpy.run_path(str(source / qualification))
    print(f"Selected tile IDs {report['winners']}; checking both full heads", flush=True)
    base = execute_head(STOCK)
    fused = execute_head(FUSED)
    errors = qual["errors"](fused[2], base[2])
    report["numerics"] = dict(loss_bitwise=torch.equal(base[0], fused[0]),
                              dx_bitwise=torch.equal(base[1], fused[1]), dw=list(errors))
    if (not torch.isfinite(base[0]).all() or not torch.isfinite(base[1]).all()
        or not report["numerics"]["loss_bitwise"] or not report["numerics"]["dx_bitwise"]
        or any(e > b for e, b in zip(errors, qual["LIMITS"]["dw"], strict=True))):
        raise ValueError("saved-CE full-head numerical check failed")
    del base, fused
    for arm in (STOCK, FUSED, FUSED, STOCK):
        execute_head(arm)
        cuda.synchronize()
    graphs = counters["stats"]["unique_graphs"]
    if graphs <= 0:
        raise ValueError("expected exact-shape compiled CE graphs during priming")

    for arm in (STOCK, FUSED):
        cuda.synchronize()
        before, free = cuda.memory_allocated(), cuda.mem_get_info()[0]
        cuda.reset_peak_memory_stats()
        result = execute_head(arm)
        cuda.synchronize()
        report["memory"][arm] = dict(before=before, peak=cuda.max_memory_allocated(),
                                     reserved=cuda.memory_reserved(), hip_free_before=free,
                                     hip_free_after=cuda.mem_get_info()[0])
        del result

    print("Measuring 12 warm paired full-head samples; saved CE stays on", flush=True)
    for pair in range(HEAD_PAIRS):
        for arm in pair_order(pair):
            row = dict(pair=pair, arm=arm, **timed(cuda, lambda: execute_head(arm)))
            report["samples"].append(row)
            keep(dict(stage="head", **row))
    report["compiled_graphs"] = [graphs, counters["stats"]["unique_graphs"]]
    if report["compiled_graphs"][0] != report["compiled_graphs"][1]:
        raise ValueError("a new graph compiled after priming")


def run_benchmark(output, source, qualification):
    """Use the frozen source for both arms and retain all samples, even on a negative result."""
    import torch
    from apertus_amd.artifacts import sha256
    from apertus_amd.entrypoint import verify_imports

    source = source.resolve()
    manifest = json.loads(Path("/apertus/source/manifest.json").read_text())
    if manifest["selection"]["commit"] != COMMIT or any(
        sha256(source / p) != manifest["files"][p] for p in (HEAD, qualification)
    ):
        raise ValueError("unexpected frozen benchmark source")
    if (torch.__version__, torch.version.hip, torch.version.git_version) != (
        "2.14.0+rocm10.1.0", "7.16.26385", "11ef10939935619f2c723ba326e3808a750a924e"
    ) or torch.cuda.device_count() != 1 or os.environ["WORLD_SIZE"] != "1":
        raise ValueError("requires pinned Torch/HIP and one GPU")
    torch.cuda.set_device(0)
    gpu = torch.cuda.get_device_properties(0)
    if gpu.name != "AMD Instinct MI300A" or not gpu.gcnArchName.startswith("gfx942:"):
        raise ValueError("requires one visible MI300A")
    report = dict(status="running", commit=COMMIT, shape=SHAPE, chunk=K, arch=gpu.gcnArchName,
                  host=socket.gethostname(), job_id=os.environ["SLURM_JOB_ID"], step_id=os.environ["SLURM_STEP_ID"],
                  saved_ce_in_both=True, workspace_bytes=0, tiles={}, samples=[], memory={})
    try:
        t = torch.cuda.tunable
        if not t.is_enabled() or t.tuning_is_enabled() or not t.read_file(
            os.environ["PYTORCH_TUNABLEOP_FILENAME"].replace("%d", "0")
        ):
            raise ValueError("expected the pinned load-only TunableOp table")
        loaded = {(entry[0], entry[1]): entry[2] for entry in t.get_results()}
        if any(loaded.get(k) != v for k, v in TUNED.items()):
            raise ValueError("pinned head algorithms did not load")
        with (output / "wgrad-timing-progress.jsonl").open("x") as journal, TemporaryDirectory(
            prefix=f"chonk-wgrad-bench-{os.environ['SLURM_JOB_ID']}-", dir="/dev/shm"
        ) as tmp:
            def keep(row):
                journal.write(json.dumps(row, allow_nan=False) + "\n")
                journal.flush()

            bridge = compile_bridge(Path(tmp))
            handles = {}
            try:
                for n, algorithms in IDS.items():
                    for i in algorithms:
                        handle = ctypes.c_void_p()
                        if bridge.wgrad_create(n, i, ctypes.byref(handle)) or not handle:
                            raise ValueError(f"qualified ID no longer supported: {n}/{i}")
                        handles[n, i] = handle
                tile_screen(torch, bridge, handles, report["tiles"], keep)
                report["winners"] = choose_tiles(report["tiles"])
                head_screen(torch, source, qualification, bridge, handles, report, keep)
            finally:
                torch.cuda.synchronize()
                for handle in handles.values():
                    bridge.wgrad_destroy(handle)
        report["verified_imports"] = verify_imports(source, manifest["files"])
        report["summary"] = paired_summary(report["samples"], HEAD_PAIRS)
        report["advance"] = eligible(report["summary"], report["memory"])
        report["status"] = "passed"
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        with (output / "wgrad-head-benchmark.json").open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)
            f.write("\n")


def check_benchmark(run):
    """Verify the complete benchmark receipt; a measured loss is not a broken run."""
    from apertus_amd.artifacts import sha256, write_json

    path = run / "output/wgrad-head-benchmark.json"
    report = json.loads(path.read_text())
    settings = json.loads((run / "resolved.json").read_text())
    rank = json.loads((run / "output/rank-0.json").read_text())
    if (report["status"] != "passed" or report["commit"] != settings["source"]["commit"] or report["commit"] != COMMIT
        or report["arch"] != rank["target"] or rank["gpu"] != "AMD Instinct MI300A" or rank["rank"] != 0
        or report["job_id"] != settings["launch"]["job_id"] or not report["saved_ce_in_both"]
        or report["shape"] != list(SHAPE) or report["chunk"] != K or report["workspace_bytes"] != 0
        or report["verified_imports"] <= 0 or report["compiled_graphs"][0] <= 0
        or report["compiled_graphs"][0] != report["compiled_graphs"][1]
        or not report["numerics"]["loss_bitwise"] or not report["numerics"]["dx_bitwise"]
        or report["winners"] != choose_tiles(report["tiles"])
        or report["summary"] != paired_summary(report["samples"], HEAD_PAIRS)
        or report["advance"] != eligible(report["summary"], report["memory"])):
        raise ValueError("fused wgrad benchmark receipt did not verify")
    write_json(run / "output/checks.json", dict(status="passed", advance=report["advance"],
               sha256=sha256(path), samples=len(report["samples"]), step_id=report["step_id"]))


if __name__ == "__main__":
    match sys.argv[1:]:
        case []:
            run_alias()
        case ["train", output, source, qualification]:
            run_benchmark(Path(output), Path(source), qualification)
        case ["check", run]:
            check_benchmark(Path(run))
        case _:
            raise SystemExit("usage: validation.py [train OUTPUT SOURCE QUALIFICATION | check RUN]")
