"""Isolate the published image's AITER attention assertions and stream JIT progress."""

from importlib import metadata
import importlib.util
import json
import os
from pathlib import Path
import shutil
import socket
import sys
import tempfile
import time

from apertus_amd.artifacts import sha256, write_json
from apertus_amd.config import CACHE_PATHS
from apertus_amd.runtime import preserve_affinity, require_affinity


IMAGE = "c6430be1510f190e634ac34add34aa20259ac6b2f82edb5b0d7de668d4e6d868"
TESTS = Path("/opt/tests/apertus-2/primus")
SEED = Path("/opt/aiter-jit")
STACK_SHA = "42e7a082e68248c29452ff0c1b75bebe9c2bb44c4d8a1240113f5a6942635b25"
POLICY_SHA = "b5e72f177206d6b864971e4ad852ed8c58f835da0ff63c413e75b96a39f076e1"
SEED_SHA = "4876a08ad1c55d0892cd91ff361716f3ba44cf1499660509e2d2b8f3d954193b"
CORE_SHA = "ec2e1e51ddace53ec7999515bf8753fa76369915b29e834d81923916bec49e4f"
NINJA_SHA = "88bc7ddf34a6c1294b3a39b6a957b4ea17c6f837ed53fd89ef581785f49bd9bb"
VERSIONS = {"torch": "2.14.0+rocm10.1.0", "amd-aiter": "0.1.22.post1",
            "triton": "3.8.0+git669b31ac.rocm10.1.0"}
ENVIRONMENT = dict(OMP_NUM_THREADS="1", MAX_JOBS="16", AITER_LOG_MORE="1",
                   GPU_ARCHS="gfx942", CU_NUM="228", AITER_USE_SYSTEM_TRITON="1",
                   BEVERIN_AITER_ATTN_CVT="1", TORCH_COMPILE_DISABLE="1", NCCL_P2P_DISABLE="1")
ATTENTION_BEGIN = "    torch.manual_seed(123)\n    q=torch.randn(1,128,2,128,"
ATTENTION_END = "    print(json.dumps(dict(status='passed',versions=versions,gpu=torch.cuda.get_device_name(),"
MARKERS = (
    ("    actual=flash_attn_func(", "forward_enter"),
    ("    actual=actual[0]", "forward_return"),
    ("    gradient=torch.randn_like(actual)\n", "forward_validated"),
    ("    actual.backward(gradient)\n", "backward_enter"),
    ("    expected.backward(gradient.float().cpu())\n", "backward_return"),
)


def instrument_attention(source):
    """Extract only the baked attention block and add nonnumerical stage markers."""
    if source.count(ATTENTION_BEGIN) != 1 or source.count(ATTENTION_END) != 1:
        raise ValueError("missing unique baked attention boundaries")
    start, stop = source.index(ATTENTION_BEGIN), source.index(ATTENTION_END)
    if stop <= start:
        raise ValueError("reversed baked attention boundaries")
    case = source[start:stop]
    for anchor, stage in MARKERS:
        if case.count(anchor) != 1:
            raise ValueError(f"missing unique attention phase anchor: {stage}")
        case = case.replace(anchor, f"    mark({stage!r})\n" + anchor)
    return "def attention():\n" + case + "    return attention_accuracy\n"


def validate_launch(plan, env, hostname):
    """Require one exclusive planned host and activate only its GPU-local leader."""
    r, p = plan["resources"], plan["procedure"]
    host = hostname.split(".", 1)[0]
    if (plan["image"]["sha256"] != IMAGE or r.get("nodelist") != host
            or (r["nodes"], r["gpus_per_node"], r["cpus_per_task"]) != (1, 4, 48)
            or r.get("reservation") != "cscs" or r["time"] != "00:20:00"
            or r["cpu_bind"] != "map_ldom:0,1,2,3" or r["distribution"] != "block:block"
            or p["kind"] != "commands" or p["timeout"] != 900
            or p["commands"] != [["python3", "-u", "/apertus/validation.py"]]):
        raise ValueError("unexpected Primus attention launch settings")
    rank, local, node, world = (int(env[key]) for key in
                               ("SLURM_PROCID", "SLURM_LOCALID", "SLURM_NODEID", "SLURM_NTASKS"))
    if (sys.flags.optimize or not 0 <= rank == local < 4 or node != 0 or world != 4
            or env["SLURM_JOB_NODELIST"] != host
            or "PREBUILD_THREAD_NUM" in env or env.get("AITER_REBUILD") not in (None, "0")
            or any(env.get(k) != value for k, value in ENVIRONMENT.items())):
        raise ValueError("unexpected attention rank, compiler, or cache controls")
    return rank


def verify_inputs(tests, seed_path):
    """Pin the baked numerical policy and the installed JIT/compiler path."""
    aiter = metadata.distribution("amd-aiter")
    paths = {tests / "check-stack.py": STACK_SHA, tests / "attention-accuracy.py": POLICY_SHA,
             seed_path / "seed.json": SEED_SHA,
             Path(aiter.locate_file("aiter/jit/core.py")): CORE_SHA,
             Path(aiter.locate_file("aiter/jit/utils/cpp_extension.py")): NINJA_SHA}
    versions = {name: metadata.version(name) for name in VERSIONS}
    if versions != VERSIONS or any(path.is_symlink() or sha256(path) != pin for path, pin in paths.items()):
        raise ValueError("baked attention scripts, seed, or installed JIT differ from reviewed inputs")
    seed = json.loads((seed_path/"seed.json").read_text())
    if (seed["packages"] != VERSIONS or seed["gpu_archs"] != "gfx942" or seed["cu_num"] != 228
            or set(seed["modules"]) != {"module_aiter_core.so"}):
        raise ValueError("unexpected baked attention seed contract")
    core = seed_path / "module_aiter_core.so"
    if core.is_symlink() or sha256(core) != seed["modules"][core.name]:
        raise ValueError("baked core module digest mismatch")
    return seed


def run(plan):
    """Keep cold attention builds private and retain progress even if the watchdog fires."""
    host = socket.gethostname().split(".", 1)[0]
    rank = validate_launch(plan, os.environ, host)
    report = Path(f"attention-rank-{rank}.json")
    row = dict(status="inactive", rank=rank, host=host, image_sha256=IMAGE, phases=[])
    if rank != 0:
        write_json(report, row)
        return
    row["status"] = "running"

    def mark(stage):
        event = {"stage": stage, "utc_ns": time.time_ns()}
        row["phases"].append(event)
        write_json(report, row)
        print(f"ATTENTION_STAGE {json.dumps(event)}", flush=True)

    try:
        mark("preflight")
        seed = verify_inputs(TESTS, SEED)
        scratch = Path(plan["scratch_root"])
        scratch.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=f"primus268-attention-{os.environ['SLURM_JOB_ID']}-", dir=scratch) as tmp:
            root = Path(tmp)
            for key, relative in CACHE_PATHS.items():
                path = root / relative
                path.mkdir(parents=True, exist_ok=True)
                os.environ[key] = str(path)
            for name in seed["modules"]:
                shutil.copyfile(SEED / name, Path(os.environ["AITER_JIT_DIR"]) / name)
            with preserve_affinity(row.setdefault("affinity", {})) as initial:
                if len(initial) != 48:
                    raise ValueError("unexpected CPU binding for AITER JIT")
                import torch

                if (torch.cuda.device_count() != 4 or torch.version.hip != "7.16.26385"
                        or torch.version.git_version != "11ef10939935619f2c723ba326e3808a750a924e"):
                    raise ValueError("unexpected ROCm runtime for attention")
                torch.cuda.set_device(0)
                torch.set_num_threads(1)
                dev = torch.cuda.get_device_properties(0)
                if torch.cuda.current_device() != 0 or not dev.gcnArchName.startswith("gfx942") or dev.multi_processor_count != 228:
                    raise ValueError("expected the first gfx942 MI300A GPU")
                from aiter import flash_attn_func
            require_affinity(initial, "isolated attention entry")
            mark("seed_ready")

            def observe(stage):
                if stage in ("forward_return", "backward_return"):
                    torch.cuda.synchronize()
                mark(stage)

            path = TESTS / "check-stack.py"
            code = compile(instrument_attention(path.read_text()), str(path), "exec")
            scope = dict(torch=torch, flash_attn_func=flash_attn_func, os=os, Path=Path,
                         importlib=importlib, __file__=str(path),
                         versions=VERSIONS, mark=observe)
            exec(code, scope)
            row["numerics"] = scope["attention"]()
            if set(row["numerics"]) != {"q", "k", "v"}:
                raise ValueError("missing attention gradient checks")
            require_affinity(initial, "isolated attention completion")
            if verify_inputs(TESTS, SEED) != seed:
                raise ValueError("immutable AITER seed changed")
            mark("numerics_passed")
        row["status"] = "passed"
    except BaseException as error:
        row.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(report, row)


if __name__ == "__main__":
    if sys.argv[1:]:
        raise SystemExit("unexpected isolated attention arguments")
    run(json.loads(Path("/apertus/resolved.json").read_text()))
