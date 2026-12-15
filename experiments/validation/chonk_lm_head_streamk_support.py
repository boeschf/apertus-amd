"""Query exact-shape hipBLASLt support without allocating matrices or launching GEMMs."""

import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory


KERNEL_MODES = {76348: "_SK0_", 84216: "_SK3_"}
LIBRARY_VERSION = 100401  # hipblasLtGetVersion encodes major * 100000 + minor * 100 + patch.

QUERY = r"""
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt-version.h>

static_assert(HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR == 4
              && HIPBLASLT_VERSION_PATCH == 1);

static void require(bool ok, const char* what, int status) {
    if (!ok) {
        std::fprintf(stderr, "%s failed: %d\n", what, status);
        std::exit(2);
    }
}

#define LT(expr) do { auto s = (expr); require(s == HIPBLAS_STATUS_SUCCESS, #expr, s); } while (0)
#define HIP(expr) do { auto s = (expr); require(s == hipSuccess, #expr, s); } while (0)

int main() {
    int ndev = 0;
    HIP(hipGetDeviceCount(&ndev));
    require(ndev == 1, "visible GPU count", ndev);
    HIP(hipSetDevice(0));
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    const std::string arch(props.gcnArchName);
    require(arch.substr(0, arch.find(':')) == "gfx942", "gfx942 architecture", 0);

    constexpr int m = 3584, n = 512, k = 200064;
    constexpr float alpha = 1.0f, beta = 0.0f;
    hipblasLtHandle_t handle;
    LT(hipblasLtCreate(&handle));
    int version = 0;
    char revision[128]{};
    LT(hipblasLtGetVersion(handle, &version));
    LT(hipblasLtGetGitRevision(handle, revision));
    require(version == 100401 && std::strncmp(revision, "39d8d603", 8) == 0, "pinned library version/revision", version);
    std::cout << "LT_QUERY library " << version << ' ' << revision << std::endl;
    hipblasLtMatmulDesc_t desc;
    LT(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    const hipblasOperation_t op = HIPBLAS_OP_N;
    LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op, sizeof(op)));
    LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op, sizeof(op)));
    hipblasLtMatrixLayout_t a, b, cd;
    LT(hipblasLtMatrixLayoutCreate(&a, HIP_R_16BF, m, k, m));
    LT(hipblasLtMatrixLayoutCreate(&b, HIP_R_16BF, k, n, k));
    LT(hipblasLtMatrixLayoutCreate(&cd, HIP_R_16BF, m, n, m));
    for (int requested : {76348, 84216}) {
        std::vector<int> ids{requested};
        std::vector<hipblasLtMatmulHeuristicResult_t> results;
        auto lookup = hipblaslt_ext::getAlgosFromIndex(handle, ids, results);
        std::cout << "LT_QUERY lookup " << requested << ' ' << int(lookup) << ' ' << results.size()
                  << ' ' << int(HIPBLAS_STATUS_INVALID_VALUE) << std::endl;
        if (lookup != HIPBLAS_STATUS_SUCCESS || results.empty()) continue;
        require(results.size() == 1, "algorithm result count", int(results.size()));
        auto& algo = results.front().algo;
        int returned = hipblaslt_ext::getIndexFromAlgo(algo);
        require(returned == requested, "algorithm identity", returned);
        size_t workspace = 0;
        auto supported = hipblaslt_ext::matmulIsAlgoSupported(handle, desc, &alpha, a, b, &beta, cd, cd,
                                                               algo, workspace);
        returned = hipblaslt_ext::getIndexFromAlgo(algo);
        require(returned == requested, "algorithm identity after support query", returned);
        std::cout << "LT_QUERY support " << requested << ' ' << int(supported) << ' ' << workspace << std::endl;
        std::cout << "LT_QUERY kernel " << requested << ' ' << hipblaslt_ext::getKernelNameFromAlgo(handle, algo)
                  << std::endl;
    }
    LT(hipblasLtMatrixLayoutDestroy(cd));
    LT(hipblasLtMatrixLayoutDestroy(b));
    LT(hipblasLtMatrixLayoutDestroy(a));
    LT(hipblasLtMatmulDescDestroy(desc));
    LT(hipblasLtDestroy(handle));
}
"""


def parse_query(text, workspace_budget):
    """Validate raw receipts and distinguish lookup, shape support and Torch's cap."""
    if type(workspace_budget) is not int or workspace_budget <= 0:
        raise ValueError("invalid Torch hipBLASLt workspace")
    rows, library = {}, None
    for line in text.splitlines():
        if not line.startswith("LT_QUERY "):
            continue
        _, kind, index, *fields = line.split()
        if kind == "library":
            if library is not None or int(index) != LIBRARY_VERSION or len(fields) != 1 or not fields[0].startswith("39d8d603"):
                raise ValueError("unexpected hipBLASLt library identity")
            library = {"version": int(index), "revision": fields[0]}
            continue
        index = int(index)
        record = rows.setdefault(index, {})
        if index not in KERNEL_MODES or kind not in {"lookup", "support", "kernel"} or kind in record:
            raise ValueError(f"unexpected or duplicate algorithm query record: {line}")
        record[kind] = fields
    if library is None or set(rows) != KERNEL_MODES.keys():
        raise ValueError("missing library or algorithm query result")

    solutions = {}
    for index, record in rows.items():
        lookup, count, invalid_value = map(int, record.get("lookup", ()))
        solution = solutions[index] = dict(lookup_status=lookup, lookup_count=count, support_status=None,
                                           required_workspace_bytes=None, kernel=None, accepted=False,
                                           within_torch_budget=False)
        if count == 0 and set(record) == {"lookup"}:
            # The pinned implementation returns INVALID_VALUE for an index absent from the runtime map.
            solution["outcome"] = "unlisted" if lookup in (0, invalid_value) else "lookup_failed"
            continue
        if (lookup, count) != (0, 1) or set(record) != {"lookup", "support", "kernel"}:
            raise ValueError(f"incomplete/inconsistent support query for {index}")
        status, required = map(int, record["support"])
        kernel, = record["kernel"]
        if (not kernel.startswith("Cijk_Ailk_Bljk_BBS_") or "_MT256x128x64_" not in kernel
                or "_ISA942_" not in kernel or KERNEL_MODES[index] not in kernel):
            raise ValueError(f"algorithm {index} did not resolve to the expected gfx942 kernel")
        if required < 0:
            raise ValueError(f"invalid workspace for {index}")
        fits = status == 0 and required < workspace_budget
        solution.update(support_status=status, required_workspace_bytes=required if status == 0 else None,
                        kernel=kernel, accepted=status == 0, within_torch_budget=fits,
                        outcome="accepted" if fits else "over_budget" if status == 0 else "rejected")
    baseline_ok = solutions[76348]["outcome"] == "accepted"
    return dict(library=library, torch_workspace_bytes=workspace_budget, baseline_confirmed=baseline_ok,
                outcome=solutions[84216]["outcome"] if baseline_ok else "invalid_baseline", solutions=solutions)


def main():
    """Compile and run only the descriptor query using the pinned image SDK."""
    import torch

    if (torch.__version__, torch.version.hip, torch.version.git_version) != (
            "2.14.0+rocm10.1.0", "7.16.26385", "11ef10939935619f2c723ba326e3808a750a924e"):
        raise ValueError("unexpected Torch or HIP build")
    if torch.cuda.device_count() != 1:
        raise ValueError("requires one visible MI300A")
    device = torch.cuda.get_device_properties(0)
    if device.gcnArchName.split(":")[0] != "gfx942" or device.name != "AMD Instinct MI300A":
        raise ValueError("requires one visible AMD Instinct MI300A (gfx942)")
    budget = torch.backends.cuda.cublaslt_workspace_size()
    if type(budget) is not int or budget <= 0:
        raise ValueError("invalid Torch hipBLASLt workspace")
    root = Path("/opt/venv/lib/python3.12/site-packages")
    sdk, libs = root / "_rocm_sdk_devel", root / "_rocm_sdk_libraries/lib"
    output = Path.cwd()
    with TemporaryDirectory(prefix=f"chonk-lt-{os.environ['SLURM_JOB_ID']}-", dir="/dev/shm") as tmp:
        source, binary = Path(tmp) / "query.cpp", Path(tmp) / "query"
        source.write_text(QUERY)
        env = dict(os.environ, TMPDIR=tmp)
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(libs), str(sdk / "lib"), env.get("LD_LIBRARY_PATH"))))
        subprocess.run(["/opt/venv/bin/hipcc", "-std=c++17", "-O1", str(source),
                        f"-I{sdk / 'include'}", f"-L{libs}", f"-L{sdk / 'lib'}",
                        f"-Wl,-rpath,{libs}", "-lhipblaslt", "-o", str(binary)],
                       env=env, check=True, timeout=60)
        linkage = subprocess.check_output(["ldd", str(binary)], text=True, env=env, timeout=10)
        if not any(line.split()[:3] == ["libhipblaslt.so.1", "=>", str(libs / "libhipblaslt.so.1")]
                   for line in linkage.splitlines()):
            raise ValueError("query would not use the pinned SDK hipBLASLt library")
        result = subprocess.run([str(binary)], text=True, stdout=subprocess.PIPE, env=env, timeout=30)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
    report = parse_query(result.stdout, budget)
    report.update(shape=dict(m=3584, n=512, k=200064), leading_dimensions=dict(a=3584, b=200064, c=3584, d=3584),
                  dtype="BF16/FP32 accumulation", transpose="NN", alpha=1, beta=0, epilogue="default",
                  host=socket.gethostname(), device=device.name, architecture=device.gcnArchName,
                  job_id=os.environ["SLURM_JOB_ID"], step_id=os.environ["SLURM_STEP_ID"], gemms_launched=0)
    with (output / "hipblaslt-support.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    if not report["baseline_confirmed"]:
        raise ValueError("baseline did not reproduce; candidate result cannot be interpreted")


if __name__ == "__main__":
    main()
