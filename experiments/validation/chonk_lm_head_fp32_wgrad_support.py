"""Query a bounded hipBLASLt shortlist for BF16-input, FP32-output Chonk wgrad."""

import json
import os
from pathlib import Path
import socket
import subprocess
from tempfile import TemporaryDirectory


QUERY = r"""
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <iostream>
#include <hip/hip_runtime_api.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <hipblaslt/hipblaslt-version.h>

static_assert(HIPBLASLT_VERSION_MAJOR == 1 && HIPBLASLT_VERSION_MINOR == 4
              && HIPBLASLT_VERSION_PATCH == 1);

static void require(bool ok, const char* what, int status) {
    if (!ok) { std::cerr << what << " failed: " << status << '\n'; std::exit(2); }
}
#define LT(expr) do { auto s = (expr); require(s == HIPBLAS_STATUS_SUCCESS, #expr, s); } while (0)
#define HIP(expr) do { auto s = (expr); require(s == hipSuccess, #expr, s); } while (0)

int main(int argc, char** argv) {
    require(argc == 2, "workspace argument", argc);
    const uint64_t cap = std::strtoull(argv[1], nullptr, 10);
    require(cap > 0, "nonzero workspace cap", 0);
    const uint64_t maximum = cap - 1; // Torch admits workspace strictly below its cap.
    int devices = 0, version = 0;
    HIP(hipGetDeviceCount(&devices));
    require(devices == 1, "one visible GPU", devices);
    HIP(hipSetDevice(0));
    hipblasLtHandle_t handle;
    LT(hipblasLtCreate(&handle));
    char revision[128]{};
    LT(hipblasLtGetVersion(handle, &version));
    LT(hipblasLtGetGitRevision(handle, revision));
    require(version == 100401 && std::strncmp(revision, "39d8d603", 8) == 0, "library identity", version);
    std::cout << "WGRAD library " << version << ' ' << revision << '\n';

    constexpr int m = 3584, k = 512, vocab = 200064, limit = 8;
    constexpr float alpha = 1.f, beta = 1.f;
    const hipblasOperation_t op_a = HIPBLAS_OP_N, op_b = HIPBLAS_OP_T;
    hipblasLtMatmulDesc_t desc;
    hipblasLtMatmulPreference_t pref;
    hipblasLtMatrixLayout_t a;
    LT(hipblasLtMatmulDescCreate(&desc, HIPBLAS_COMPUTE_32F, HIP_R_32F));
    LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSA, &op_a, sizeof(op_a)));
    LT(hipblasLtMatmulDescSetAttribute(desc, HIPBLASLT_MATMUL_DESC_TRANSB, &op_b, sizeof(op_b)));
    LT(hipblasLtMatmulPreferenceCreate(&pref));
    LT(hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                            &maximum, sizeof(maximum)));
    LT(hipblasLtMatrixLayoutCreate(&a, HIP_R_16BF, m, k, m));
    for (const int n : {8192, 3456}) {
        hipblasLtMatrixLayout_t b, cd;
        LT(hipblasLtMatrixLayoutCreate(&b, HIP_R_16BF, n, k, vocab));
        LT(hipblasLtMatrixLayoutCreate(&cd, HIP_R_32F, m, n, m));
        hipblasLtMatmulHeuristicResult_t rows[limit]{};
        int count = 0;
        const auto query = hipblasLtMatmulAlgoGetHeuristic(handle, desc, a, b, cd, cd,
                                                           pref, limit, rows, &count);
        require((query == HIPBLAS_STATUS_SUCCESS && count >= 0 && count <= limit)
                || (query == HIPBLAS_STATUS_NOT_SUPPORTED && count == 0), "heuristic query", query);
        std::cout << "WGRAD shape " << n << ' ' << count << ' '
                  << (query == HIPBLAS_STATUS_SUCCESS ? "ok" : "not_supported") << '\n';
        for (int i = 0; i < count; ++i) {
            const auto state = rows[i].state;
            if (state != HIPBLAS_STATUS_SUCCESS) {
                std::cout << "WGRAD reject " << n << ' ' << i << ' ' << int(state) << '\n';
                continue;
            }
            auto algo = rows[i].algo;
            const int id = hipblaslt_ext::getIndexFromAlgo(algo);
            size_t workspace = 0;
            const auto support = hipblaslt_ext::matmulIsAlgoSupported(handle, desc, &alpha, a, b, &beta,
                                                                    cd, cd, algo, workspace);
            require(id >= 0 && id == hipblaslt_ext::getIndexFromAlgo(algo), "algorithm identity", id);
            std::cout << "WGRAD algo " << n << ' ' << i << ' ' << id << ' ' << int(support) << ' '
                      << workspace << ' ' << (support == HIPBLAS_STATUS_SUCCESS
                           ? hipblaslt_ext::getKernelNameFromAlgo(handle, algo) : "-") << '\n';
        }
        LT(hipblasLtMatrixLayoutDestroy(cd));
        LT(hipblasLtMatrixLayoutDestroy(b));
    }
    LT(hipblasLtMatrixLayoutDestroy(a));
    LT(hipblasLtMatmulPreferenceDestroy(pref));
    LT(hipblasLtMatmulDescDestroy(desc));
    LT(hipblasLtDestroy(handle));
}
"""


def parse_query(text, budget):
    """Check complete receipts; an empty shortlist is a measured negative outcome."""
    if type(budget) is not int or budget <= 0:
        raise ValueError("invalid Torch workspace cap")
    library, shapes = None, {}
    for line in text.splitlines():
        if not line.startswith("WGRAD "):
            continue
        _, kind, *fields = line.split()
        if kind == "library":
            version, revision = fields
            if library or version != "100401" or not revision.startswith("39d8d603"):
                raise ValueError("unexpected hipBLASLt identity")
            library = dict(version=int(version), revision=revision)
            continue
        n, *fields = fields
        n = int(n)
        if n not in (8192, 3456):
            raise ValueError(f"unexpected tile shape {n}")
        if kind == "shape":
            count, status = fields
            if n in shapes or not 0 <= int(count) <= 8 or not (
                status == "ok" or status == "not_supported" and int(count) == 0
            ):
                raise ValueError(f"invalid shortlist header: {line}")
            shapes[n] = dict(count=int(count), status=status, results=[])
            continue
        index, *fields = fields
        shape = shapes.get(n)
        if shape is None or int(index) != len(shape["results"]) or int(index) >= shape["count"]:
            raise ValueError(f"out-of-order or excess shortlist result: {line}")
        if kind == "reject":
            status, = map(int, fields)
            if status <= 0:
                raise ValueError(f"invalid rejection: {line}")
            result = dict(heuristic_status=status, eligible=False)
        elif kind == "algo":
            ident, status, workspace = map(int, fields[:3])
            kernel, = fields[3:]
            if min(ident, status, workspace) < 0 or (status == 0) == (kernel == "-"):
                raise ValueError(f"invalid algorithm result: {line}")
            result = dict(heuristic_status=0, id=ident, beta_one_status=status,
                          workspace_bytes=workspace if status == 0 else None,
                          kernel=kernel if status == 0 else None, eligible=status == 0 and workspace < budget)
        else:
            raise ValueError(f"unknown receipt record: {line}")
        shape["results"].append(result)
    if library is None or set(shapes) != {8192, 3456} or any(
        len(shape["results"]) != shape["count"] for shape in shapes.values()
    ):
        raise ValueError("incomplete hipBLASLt query")
    return dict(library=library, torch_workspace_bytes=budget, tiles=shapes,
                both_have_eligible_algorithms=all(any(r["eligible"] for r in s["results"]) for s in shapes.values()))


def main():
    """Compile and run a descriptor-only probe inside the pinned image."""
    import torch

    if (torch.__version__, torch.version.hip, torch.version.git_version) != (
        "2.14.0+rocm10.1.0", "7.16.26385", "11ef10939935619f2c723ba326e3808a750a924e"
    ) or torch.cuda.device_count() != 1:
        raise ValueError("requires the pinned Torch/HIP build and one GPU")
    device = torch.cuda.get_device_properties(0)
    if device.name != "AMD Instinct MI300A" or device.gcnArchName.split(":")[0] != "gfx942":
        raise ValueError("requires one visible MI300A")
    budget = torch.backends.cuda.cublaslt_workspace_size()
    if type(budget) is not int or budget <= 0:
        raise ValueError("invalid Torch workspace cap")
    root = Path("/opt/venv/lib/python3.12/site-packages")
    sdk, libs = root / "_rocm_sdk_devel", root / "_rocm_sdk_libraries/lib"
    with TemporaryDirectory(prefix=f"chonk-wgrad-lt-{os.environ['SLURM_JOB_ID']}-", dir="/dev/shm") as tmp:
        source, binary = Path(tmp) / "query.cpp", Path(tmp) / "query"
        source.write_text(QUERY)
        env = dict(os.environ, TMPDIR=tmp)
        env["LD_LIBRARY_PATH"] = ":".join(filter(None, (str(libs), str(sdk / "lib"), env.get("LD_LIBRARY_PATH"))))
        subprocess.run(["/opt/venv/bin/hipcc", "-std=c++17", "-O1", str(source), f"-I{sdk / 'include'}",
                        f"-L{libs}", f"-L{sdk / 'lib'}", f"-Wl,-rpath,{libs}", "-lhipblaslt", "-o", str(binary)],
                       env=env, check=True, timeout=60)
        linkage = subprocess.check_output(["ldd", str(binary)], text=True, env=env, timeout=10)
        if not any(line.split()[:3] == ["libhipblaslt.so.1", "=>", str(libs / "libhipblaslt.so.1")]
                   for line in linkage.splitlines()):
            raise ValueError("probe would not use pinned hipBLASLt")
        result = subprocess.run([str(binary), str(budget)], env=env, text=True, stdout=subprocess.PIPE, timeout=30)
        print(result.stdout, end="", flush=True)
        result.check_returncode()
    report = parse_query(result.stdout, budget)
    report.update(m=3584, k=512, transpose="NT", leading_dimensions=[3584, 200064, 3584, 3584],
                  a_b="BF16", c_d="FP32", compute="FP32", alpha=1, beta=1,
                  pointer_alias_tested=False, gemms_launched=0, host=socket.gethostname(),
                  device=device.name, architecture=device.gcnArchName,
                  job_id=os.environ["SLURM_JOB_ID"], step_id=os.environ["SLURM_STEP_ID"])
    with Path("hipblaslt-wgrad-support.json").open("x") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
