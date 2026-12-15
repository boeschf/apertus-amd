"""Compare two explicit hipBLASLt kernels for the exact chunked-head BF16 dgrad."""

import ctypes as ct
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import socket
from statistics import median
import subprocess
from tempfile import TemporaryDirectory


M, N, K = 3584, 512, 200064
BASELINE, CANDIDATE = 76348, 84216
SEED, WARMUP, PAIRS, CALLS = 20261215, 16, 12, 8
REQUIRED_BYTES, CAP_BYTES = 28 * 1024**2, 80 * 1024**2
RTOL, ATOL, MAX_REL_L2 = 0.008, 0.0005, 0.003
# Exact names from the pinned 807222.1 support receipt, not just the tile and Stream-K mode.
KERNEL_SHA256 = {
    BASELINE: "140e0af821d2a0b049b1fc68ef77b3d6e42638a0a075e66e8016a7bbc07e36c9",
    CANDIDATE: "986faf083a07272e6cd597978234097c9a1c93aee2620c99a76dcf4058655085",
}

HELPER = r"""
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt-version.h>

static_assert(HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR == 4
              && HIPBLASLT_VERSION_PATCH == 1);

static hipblasLtHandle_t handle{};
static hipblasLtMatmulDesc_t desc{};
static hipblasLtMatrixLayout_t a{}, b{}, cd{};
static hipblasLtMatmulAlgo_t algos[2];
static size_t required[2];
static std::string names[2];
static constexpr int ids[] = {76348, 84216};
static constexpr float alpha = 1.f, beta = 0.f;

#define LT(expr) do { const auto s = (expr); if (s != HIPBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s failed: %d\n", #expr, int(s)); return int(s); } } while (0)

extern "C" int setup(int m, int n, int k, size_t cap) {
    if (m != 3584 || n != 512 || k != 200064 || handle) return -1;
    LT(hipblasLtCreate(&handle));
    int version = 0;
    char revision[128]{};
    LT(hipblasLtGetVersion(handle, &version));
    LT(hipblasLtGetGitRevision(handle, revision));
    if (version != 100401 || std::strncmp(revision, "39d8d603", 8) != 0) return -2;
    LT(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t op = HIPBLAS_OP_N;
    LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
    LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op, sizeof(op)));
    LT(hipblasLtMatrixLayoutCreate(&a, HIP_R_16BF, m, k, m));
    LT(hipblasLtMatrixLayoutCreate(&b, HIP_R_16BF, k, n, k));
    LT(hipblasLtMatrixLayoutCreate(&cd, HIP_R_16BF, m, n, m));
    for (int arm = 0; arm < 2; ++arm) {
        std::vector<int> wanted{ids[arm]};
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        LT(hipblaslt_ext::getAlgosFromIndex(handle, wanted, results));
        if (results.size() != 1) return -3;
        auto& algo = results.front().algo;
        if (hipblaslt_ext::getIndexFromAlgo(algo) != ids[arm]) return -4;
        LT(hipblaslt_ext::matmulIsAlgoSupported(handle, desc, &alpha, a, b, &beta, cd, cd,
                                               algo, required[arm]));
        if (hipblaslt_ext::getIndexFromAlgo(algo) != ids[arm] || required[arm] >= cap) return -5;
        names[arm] = hipblaslt_ext::getKernelNameFromAlgo(handle, algo);
        algos[arm] = algo;
    }
    return 0;
}

extern "C" const char* kernel_name(int arm) { return names[arm].c_str(); }
extern "C" size_t workspace_required(int arm) { return required[arm]; }

extern "C" int launch(int arm, int count, const void* weight, const void* logits_grad, void* output,
                       void* workspace, size_t cap, hipStream_t stream) {
    if (arm < 0 || arm > 1 || count < 1 || cap <= required[arm]) return -6;
    for (int i = 0; i < count; ++i) {
        LT(hipblasLtMatmul(handle, desc, &alpha, weight, a, logits_grad, b, &beta,
                           output, cd, output, cd, &algos[arm], workspace, cap, stream));
    }
    return 0;
}

extern "C" int teardown() {
    LT(hipblasLtMatrixLayoutDestroy(cd));
    LT(hipblasLtMatrixLayoutDestroy(b));
    LT(hipblasLtMatrixLayoutDestroy(a));
    LT(hipblasLtMatmulDescDestroy(desc));
    LT(hipblasLtDestroy(handle));
    return 0;
}
"""


def pair_orders():
    """Alternate AB and BA pairs with the same number of observations per arm."""
    return [(0, 1) if i % 2 == 0 else (1, 0) for i in range(PAIRS)]


def timing_summary(samples):
    """Require every sample and report paired speedup separately from arm medians."""
    algorithms = (BASELINE, CANDIDATE)
    if len(samples) != 2 * PAIRS:
        raise ValueError("missing or excess timing samples")
    arms, ratios = {aid: [] for aid in algorithms}, []
    for pair, order in enumerate(pair_orders()):
        times = {}
        for arm, row in zip(order, samples[2 * pair:2 * pair + 2], strict=True):
            aid = algorithms[arm]
            if (row["pair"], row["arm"], row["algorithm"], row["calls"]) != (pair, arm, aid, CALLS):
                raise ValueError("reordered or misidentified timing sample")
            ms = row["block_ms"] / CALLS
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError("invalid GPU event timing")
            times[aid] = ms
            arms[aid].append(ms)
        ratios.append(times[BASELINE] / times[CANDIDATE])
    return dict(
        arms={aid: dict(median_ms=median(v), min_ms=min(v), max_ms=max(v)) for aid, v in arms.items()},
        paired_speedup=median(ratios),
        candidate_faster_pairs=sum(ratio > 1 for ratio in ratios),
    )


def load_helper(directory):
    """Build a small host-only launcher and link it to the pinned SDK library."""
    root = Path("/opt/venv/lib/python3.12/site-packages")
    sdk, libs = root / "_rocm_sdk_devel", root / "_rocm_sdk_libraries/lib"
    source, binary = directory / "benchmark.cpp", directory / "benchmark.so"
    source.write_text(HELPER)
    env = dict(os.environ, TMPDIR=str(directory))
    env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(libs), str(sdk / "lib"), env.get("LD_LIBRARY_PATH"))))
    subprocess.run(["/opt/venv/bin/hipcc", "-std=c++17", "-O2", "-fPIC", "-shared", str(source),
                    f"-I{sdk / 'include'}", f"-L{libs}", f"-L{sdk / 'lib'}", f"-Wl,-rpath,{libs}",
                    "-lhipblaslt", "-o", str(binary)], env=env, check=True, timeout=60)
    linkage = subprocess.check_output(["ldd", str(binary)], env=env, text=True, timeout=10)
    if not any(line.split()[:3] == ["libhipblaslt.so.1", "=>", str(libs / "libhipblaslt.so.1")]
               for line in linkage.splitlines()):
        raise ValueError("helper would not use the pinned hipBLASLt library")
    helper = ct.CDLL(str(binary))
    helper.setup.argtypes = [ct.c_int] * 3 + [ct.c_size_t]
    helper.kernel_name.argtypes, helper.kernel_name.restype = [ct.c_int], ct.c_char_p
    helper.workspace_required.argtypes, helper.workspace_required.restype = [ct.c_int], ct.c_size_t
    helper.launch.argtypes = [ct.c_int] * 2 + [ct.c_void_p] * 4 + [ct.c_size_t, ct.c_void_p]
    helper.teardown.argtypes = []
    return helper


def check_status(code, operation):
    if code != 0:
        raise RuntimeError(f"{operation} returned {code}")


def error_metrics(torch, output, reference, reference_norm):
    """Compare every output element to the independent FP32 result."""
    actual = output.float()
    if not torch.isfinite(actual).all().item():
        return dict(passed=False, finite=False)
    delta = (actual - reference).abs()
    rel_l2 = torch.linalg.vector_norm(delta).item() / reference_norm
    failures = int((delta > ATOL + RTOL * reference.abs()).sum().item())
    return dict(passed=failures == 0 and rel_l2 <= MAX_REL_L2, finite=True, rel_l2=rel_l2,
                max_abs=delta.max().item(), outside_tolerance=failures,
                differs_from_rounded_reference=int((output != reference.to(torch.bfloat16)).sum().item()))


def run_benchmark(torch, helper, budget, report):
    """Run correctness and memory checks outside the timed, counterbalanced pairs."""
    cuda, device = torch.cuda, torch.device("cuda:0")
    stream = cuda.Stream(device=device)
    rng = torch.Generator(device=device).manual_seed(SEED)
    with torch.inference_mode(), cuda.stream(stream):
        weight = torch.empty((K, M), device=device, dtype=torch.bfloat16).normal_(0, 0.02, generator=rng)
        logits_grad = torch.empty((N, K), device=device, dtype=torch.bfloat16).normal_(0, 0.1, generator=rng)
        output = torch.empty((N, M), device=device, dtype=torch.bfloat16)
        workspace = torch.empty(budget, device=device, dtype=torch.uint8)
        # Force ordinary full FP32 rocBLAS for the reference, never either measured hipBLASLt candidate.
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.preferred_blas_library("cublas")
        torch.cuda.tunable.enable(False)
        reference = torch.mm(logits_grad.float(), weight.float())
        reference_norm = torch.linalg.vector_norm(reference).item()
        if reference.dtype != torch.float32 or not math.isfinite(reference_norm) or reference_norm <= 0:
            raise ValueError("invalid FP32 reference")
        stream.synchronize()
        args = (weight.data_ptr(), logits_grad.data_ptr(), output.data_ptr(), workspace.data_ptr(),
                budget, stream.cuda_stream)

        def launch(arm, count):
            check_status(helper.launch(arm, count, *args), f"hipblasLtMatmul({(BASELINE, CANDIDATE)[arm]})")

        # Record first-use correctness and memory before any timing. The Torch
        # allocator cannot record internal HIP peaks; mem_get_info is an endpoint check only.
        for arm, aid in enumerate((BASELINE, CANDIDATE)):
            output.fill_(float("nan"))
            stream.synchronize()
            cuda.reset_peak_memory_stats(device)
            free_before, _ = cuda.mem_get_info(device)
            allocated_before, reserved_before = cuda.memory_allocated(device), cuda.memory_reserved(device)
            launch(arm, 1)
            stream.synchronize()
            free_after, _ = cuda.mem_get_info(device)
            report["arms"][aid]["memory"] = dict(
                torch_allocated_before=allocated_before, torch_reserved_before=reserved_before,
                torch_peak_allocated=cuda.max_memory_allocated(device), torch_peak_reserved=cuda.max_memory_reserved(device),
                hip_free_before=free_before, hip_free_after=free_after)
            report["arms"][aid]["first_output"] = error_metrics(torch, output, reference, reference_norm)
        if not all(arm["first_output"]["passed"] for arm in report["arms"].values()):
            raise ValueError("first output failed the FP32 reference gate")

        def torch_deltas(algorithm):
            mem = report["arms"][algorithm]["memory"]
            return [mem[f"torch_peak_{k}"] - mem[f"torch_{k}_before"] for k in ("allocated", "reserved")]

        report["no_extra_torch_peak"] = all(c <= b for b, c in zip(
            torch_deltas(BASELINE), torch_deltas(CANDIDATE), strict=True))
        if not report["no_extra_torch_peak"]:
            raise ValueError("candidate increased the Torch allocator peak delta")

        # The same stream, buffers and event objects serve both algorithms.
        start, end = cuda.Event(enable_timing=True), cuda.Event(enable_timing=True)
        for arm in (0, 1, 1, 0):
            launch(arm, WARMUP // 2)
            stream.synchronize()
        start.record(stream)
        end.record(stream)
        end.synchronize()  # Initialize timing events before the first sample.
        for pair, order in enumerate(pair_orders()):
            for arm in order:
                start.record(stream)
                launch(arm, CALLS)
                end.record(stream)
                end.synchronize()
                elapsed = start.elapsed_time(end)
                if not math.isfinite(elapsed):
                    report["invalid_event_ms"] = repr(elapsed)
                    raise ValueError("nonfinite GPU event timing")
                report["samples"].append(dict(pair=pair, arm=arm, algorithm=(BASELINE, CANDIDATE)[arm],
                                              block_ms=elapsed, calls=CALLS))

        # The final timed pair is BA. Check its last output, then check the
        # candidate again after repetition (no warm sample includes these checks).
        report["arms"][BASELINE]["after_timing"] = error_metrics(torch, output, reference, reference_norm)
        output.fill_(float("nan"))
        launch(1, 1)
        report["arms"][CANDIDATE]["after_timing"] = error_metrics(torch, output, reference, reference_norm)
        report["timing"] = timing_summary(report["samples"])
        if not all(arm["after_timing"]["passed"] for arm in report["arms"].values()):
            raise ValueError("repeated output failed the FP32 reference gate")


def main():
    """Fail closed on image, algorithm, workspace, numeric, or timing drift."""
    import torch

    if (torch.__version__, torch.version.hip, torch.version.git_version) != (
            "2.14.0+rocm10.1.0", "7.16.26385", "11ef10939935619f2c723ba326e3808a750a924e"):
        raise ValueError("unexpected Torch or HIP build")
    cuda = torch.cuda
    if cuda.device_count() != 1:
        raise ValueError("requires exactly one visible GPU")
    cuda.set_device(0)
    device = cuda.get_device_properties(0)
    if device.name != "AMD Instinct MI300A" or device.gcnArchName.split(":")[0] != "gfx942":
        raise ValueError("requires one gfx942 MI300A")
    budget = torch.backends.cuda.cublaslt_workspace_size()
    if budget != CAP_BYTES:
        raise ValueError("Torch workspace cap differs from the accepted support probe")
    report = dict(status="running", host=socket.gethostname(), arch=device.gcnArchName,
                  job_id=os.environ["SLURM_JOB_ID"], step_id=os.environ["SLURM_STEP_ID"],
                  mnk=[M, N, K], lda_ldb_ldc_ldd=[M, K, M, M], transpose="NN",
                  dtype="BF16 inputs/output, FP32 accumulation", workspace_bytes=budget,
                  seed=SEED, weights_std=0.02, logits_grad_std=0.1, alpha=1, beta=0,
                  warmup_per_arm=WARMUP, timed_pairs=PAIRS, calls_per_sample=CALLS,
                  rtol=RTOL, atol=ATOL, max_rel_l2=MAX_REL_L2, arms={}, samples=[])
    try:
        with TemporaryDirectory(prefix=f"chonk-lt-bench-{report['job_id']}-", dir="/dev/shm") as tmp:
            helper = load_helper(Path(tmp))
            check_status(helper.setup(M, N, K, budget), "pinned hipBLASLt setup")
            try:
                for arm, aid in enumerate((BASELINE, CANDIDATE)):
                    required = helper.workspace_required(arm)
                    name = helper.kernel_name(arm).decode()
                    if required != REQUIRED_BYTES or sha256(name.encode()).hexdigest() != KERNEL_SHA256[aid]:
                        raise ValueError(f"kernel or workspace differs from the support probe: {aid}")
                    report["arms"][aid] = dict(kernel=name, required_workspace_bytes=required)
                run_benchmark(torch, helper, budget, report)
            finally:
                cuda.synchronize()
                check_status(helper.teardown(), "hipBLASLt teardown")
        report["status"] = "passed"
    except Exception as error:
        report.update(status="failed", error=str(error))
        raise
    finally:
        with Path("hipblaslt-benchmark.json").open("x") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")


if __name__ == "__main__":
    main()
