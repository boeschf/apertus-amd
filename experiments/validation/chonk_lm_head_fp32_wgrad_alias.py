"""Check hipBLASLt in-place FP32 wgrad on Torch-owned buffers and streams."""

import ctypes
import json
import math
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory


M, K, V, TILE = 3584, 512, 200064, 8192
TAIL = V % TILE
IDS = {
    TILE: (95986, 95980, 95990, 95983, 95984, 95982, 95981, 95991),
    TAIL: (96164, 96554, 96387, 96541, 96165, 96169, 96167, 96364),
}
TESTS = ("zero", "nonzero_cancellation")
RTOL = ATOL = 2e-5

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


def main():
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


if __name__ == "__main__":
    main()
