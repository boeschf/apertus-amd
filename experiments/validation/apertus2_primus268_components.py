"""Run the published Primus GPU checks and retain their native numerical receipts."""

import hashlib
import json
import os
from pathlib import Path
import re
import shlex
import socket
import subprocess
import sys
import tempfile

from apertus_amd.artifacts import write_json


TESTS = Path("/opt/tests/apertus-2/primus")
HOSTS = ("nid002988", "nid002994")
STAGES = ("stack", "seed", "lifetime")
CORRECTED_STACK = "stack-tp1"
IMAGE = "c6430be1510f190e634ac34add34aa20259ac6b2f82edb5b0d7de668d4e6d868"
BAKED_STACK_SHA256 = "42e7a082e68248c29452ff0c1b75bebe9c2bb44c4d8a1240113f5a6942635b25"
CORRECTED_STACK_SHA256 = "3ec2a74b91be0c8f89f997135c1279828a257f31aecc1e49d3cdea86b70d0d8f"
ATTENTION_HELPER_SHA256 = "b5e72f177206d6b864971e4ad852ed8c58f835da0ff63c413e75b96a39f076e1"
TP_CALL = b"newton_schulz_tp(grad, steps=5, coefficient_type='polar_express')"


def corrected_reference(tests, scratch):
    """Copy the exact baked fixture with only its missing unsharded argument supplied."""
    original = (tests / "check-stack.py").read_bytes()
    attention = (tests / "attention-accuracy.py").read_bytes()
    if (hashlib.sha256(original).hexdigest() != BAKED_STACK_SHA256
            or hashlib.sha256(attention).hexdigest() != ATTENTION_HELPER_SHA256
            or original.count(TP_CALL) != 1):
        raise ValueError("baked Primus reference fixture differs from the reviewed bytes")
    corrected = original.replace(TP_CALL, TP_CALL[:-1] + b", tp_group=None)")
    if hashlib.sha256(corrected).hexdigest() != CORRECTED_STACK_SHA256:
        raise ValueError("unexpected corrected Primus fixture bytes")
    script = scratch / "check-stack.py"
    for path, contents in ((script, corrected), (scratch / "attention-accuracy.py", attention)):
        with path.open("xb") as stream:
            stream.write(contents)
    return script


def allocated_hosts(nodelist):
    """Expand only the explicit two-node allocation required by this gate."""
    compact = re.fullmatch(r"nid\[([0-9]{6}),([0-9]{6})\]", nodelist)
    order = tuple(f"nid{n}" for n in compact.groups()) if compact else tuple(nodelist.split(","))
    if order != HOSTS:
        raise ValueError("unexpected ordered Slurm allocation")
    return order


def placement(env, hostname):
    """Check the actual host and Slurm block placement before selecting a GPU."""
    order = allocated_hosts(env["SLURM_JOB_NODELIST"])
    rank, node, local = (int(env[k]) for k in ("SLURM_PROCID", "SLURM_NODEID", "SLURM_LOCALID"))
    if (int(env["SLURM_NTASKS"]) != 8 or not 0 <= rank < 8 or divmod(rank, 4) != (node, local)
            or hostname.split(".", 1)[0] != order[node]):
        raise ValueError("unexpected Primus component rank placement")
    return rank, node, local


def native_receipt(stage, text, rank):
    """Require the numerical success marker, not just the executable's exit status."""
    if stage == "lifetime":
        line = (f"PASS rank={rank}: UCCL CXI dispatch/combine exact, "
                "post-destroy recorded storage/stream/RCCL valid")
        if text.splitlines().count(line) != 1:
            raise ValueError("missing exact CXI lifetime receipt")
        return {"native": line}
    records = []
    for match in re.finditer(r"(?m)^\{", text):
        try:
            obj, _ = json.JSONDecoder().raw_decode(text[match.start():])
        except ValueError:
            continue
        if isinstance(obj, dict) and obj.get("status") == "passed":
            records.append(obj)
    record, = records
    if stage in ("stack", CORRECTED_STACK):
        if (record.get("versions", {}).get("emerging-optimizers") != "0.4.0"
                or record.get("compute_units") != 228
                or "attention forward/backward" not in record.get("scope", "")):
            raise ValueError("missing Primus 26.8 GPU stack result")
    elif (record.get("seed") != "/opt/aiter-jit"
          or "single-GPU RMSNorm" not in record.get("scope", "")):
        raise ValueError("missing GPU AITER seed reuse result")
    return record


def run_gate(stage):
    """Run image component checks using only job-local temporary/cache storage."""
    if stage not in (*STAGES, CORRECTED_STACK):
        raise ValueError("unknown Primus test stage")
    plan = json.loads(Path("/apertus/resolved.json").read_text())
    resources = plan["resources"]
    if (plan["image"]["sha256"] != IMAGE or resources.get("nodelist") != ",".join(HOSTS)
            or (resources["nodes"], resources["gpus_per_node"]) != (2, 4)):
        raise ValueError("unexpected frozen Primus component configuration")
    rank, node, local = placement(os.environ, socket.gethostname())
    row = dict(stage=stage, rank=rank, host=HOSTS[node], status="inactive")
    if local == 0 or stage == "lifetime":
        with tempfile.TemporaryDirectory(prefix="apertus-primus268-", dir="/dev/shm") as tmp:
            env = dict(os.environ, TMPDIR=tmp)
            for key in ("XDG_CACHE_HOME", "TRITON_CACHE_DIR", "TORCH_EXTENSIONS_DIR",
                        "TORCHINDUCTOR_CACHE_DIR", "MIOPEN_USER_DB_PATH", "MIOPEN_CUSTOM_CACHE_DIR"):
                folder = Path(tmp) / key.lower()
                folder.mkdir()
                env[key] = str(folder)
            if stage in ("stack", CORRECTED_STACK):
                env["NCCL_P2P_DISABLE"] = "1"  # The baked reference test checks this image default.
                env["AITER_JIT_DIR"] = "/opt/aiter-jit"  # The test copies its baked seed privately.
                script = TESTS / "check-stack.py"
                if stage == CORRECTED_STACK:
                    script = corrected_reference(TESTS, Path(tmp))
                    row["fixture_sha256"] = CORRECTED_STACK_SHA256
                cmd = ["bash", str(TESTS/"with-reference-env.sh"), sys.executable, "-u", str(script)]
            elif stage == "seed":
                cmd = [sys.executable, "-u", str(TESTS/"aiter-seed-smoke.py")]
            else:
                # The image has no Slurm client. Satisfy only the baked test's
                # hostnames lookup from checked Slurm metadata; its distributed
                # topology, dispatch, combine and lifetime checks are unchanged.
                shim = Path(tmp) / "scontrol"
                command = [sys.executable, "-B", str(Path(__file__)), "hostnames"]
                shim.write_text(f"#!/bin/sh\nexec {shlex.join(command)} \"$@\"\n")
                shim.chmod(0o700)
                env["PATH"] = f"{tmp}:{env['PATH']}"
                env["NCCL_P2P_DISABLE"] = "0"
                env.pop("MASTER_ADDR", None)
                env.pop("MASTER_PORT", None)
                cmd = [sys.executable, "-u", str(TESTS/"uccl-lifetime-smoke.py")]
            result = subprocess.run(cmd, env=env, text=True, stdout=subprocess.PIPE)
            print(result.stdout, end="", flush=True)
            result.check_returncode()
            row.update(status="passed", native=native_receipt(stage, result.stdout, rank))
    write_json(Path.cwd() / f"primus-gate-rank-{rank}.json", row)


def verify(directory):
    """Require all active native receipts and the intended deliberately inactive ranks."""
    result = json.loads((directory/"result.json").read_text())
    stages = tuple(s["argv"][-1] for s in result.get("commands", []))
    if result["status"] != "passed" or stages not in (STAGES, (CORRECTED_STACK,)):
        raise ValueError("incomplete Primus component run")
    for i, stage in enumerate(stages):
        for rank in range(8):
            row = json.loads((directory/"output"/str(i)/f"primus-gate-rank-{rank}.json").read_text())
            expected = "passed" if rank % 4 == 0 or stage == "lifetime" else "inactive"
            if ((row["stage"], row["rank"], row["host"], row["status"]) !=
                    (stage, rank, HOSTS[rank//4], expected) or ("native" in row) != (expected == "passed")):
                raise ValueError(f"invalid {stage} receipt for rank {rank}")
            if stage == CORRECTED_STACK and expected == "passed" and row.get("fixture_sha256") != CORRECTED_STACK_SHA256:
                raise ValueError("invalid corrected fixture identity")
    return dict(status="passed", checks=list(stages), hosts=list(HOSTS),
                lifetime_ranks=8 if "lifetime" in stages else 0)


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["hostnames", "show", "hostnames", nodelist] if nodelist == os.environ["SLURM_JOB_NODELIST"]:
            print(*allocated_hosts(nodelist), sep="\n")
        case ["verify", directory]:
            print(json.dumps(verify(Path(directory)), indent=2))
        case [stage]:
            run_gate(stage)
        case _:
            raise SystemExit("unexpected Primus component invocation")
