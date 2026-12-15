"""Resolve, freeze, and install explicit library settings and GEMM tables."""

from hashlib import sha256
import json
from pathlib import Path
import re


EXECUTION_KEYS = frozenset({
    "NCCL_RUNTIME_CONNECT", "NCCL_DEBUG_SUBSYS", "NCCL_MAX_NCHANNELS", "NCCL_MAX_P2P_NCHANNELS",
    "HSA_KERNARG_POOL_SIZE", "TORCH_FR_BUFFER_SIZE", "TORCH_NCCL_TRACE_BUFFER_SIZE",
    "TORCH_NCCL_ENABLE_TIMING", "TORCH_NCCL_DUMP_ON_TIMEOUT", "TORCH_NCCL_DEBUG_INFO_TEMP_FILE",
})
WGRAD_TABLE = "lm_head_wgrad_hipblaslt"
WGRAD_FILE = "lm-head-wgrad-hipblaslt.csv"
WGRAD_ENV = "MEGATRON_LM_HEAD_WGRAD_HIPBLASLT_TABLE"
WGRAD_HELPER = "megatron/core/models/gpt/_lm_head_wgrad_hipblaslt.so"
GEMM_PREFIXES = ("PYTORCH_TUNABLEOP_", "TE_HIPBLASLT_", WGRAD_ENV)
TABLES = ("tunableop", "hipblaslt")


def tuning_tables(tuning):
    """Keep the new direct table absent from historical recipes and identities."""
    return {**{k: f"{k}.csv" for k in TABLES},
            **({WGRAD_TABLE: WGRAD_FILE} if WGRAD_TABLE in tuning else {})}


def declared_execution_environment(value):
    """Read tracked library controls for tuned recipes and historical split recipes."""
    if "execution_environment" in value:
        return value["execution_environment"]
    # Some legacy recipes declare tables but had no validator-set variables.
    if "gemm_tuning" not in value or "legacy_cache_inputs_sha256" in value:
        return {}
    return {k: v for k, v in value.get("environment", {}).items() if k in EXECUTION_KEYS}


def identity(value):
    """Return path-independent inputs for provenance and cache compatibility."""
    gemm = value.get("gemm_tuning", {})
    tables = tuning_tables(gemm)
    return {
        "execution_environment": declared_execution_environment(value),
        "gemm_tuning": {k: v["sha256"] if k in tables else v for k, v in gemm.items()},
    }


def identity_digest(value):
    """Hash the canonical execution inputs without including host paths."""
    return sha256(json.dumps(identity(value), sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def resolve(value, recipe: Path, base_env):
    """Validate the optional recipe inputs and resolve verified table paths."""
    if WGRAD_ENV in base_env:
        raise ValueError(f"{WGRAD_ENV} is set exclusively by the frozen direct wgrad table")
    if (value["procedure"]["kind"] == "commands"
            and ({"execution_environment", "gemm_tuning", "legacy_cache_inputs_sha256"} & value.keys())):
        raise ValueError("native commands do not use training execution or GEMM inputs")
    if "execution_environment" in value:
        env = value["execution_environment"]
        if not isinstance(env, dict) or not all(
            k in EXECUTION_KEYS and isinstance(v, str) and "\0" not in v for k, v in env.items()
        ):
            raise ValueError("invalid execution_environment")
    if "execution_environment" in value or "gemm_tuning" in value:
        watchdog = (base_env | value.get("execution_environment", {})).get("TORCH_NCCL_DEBUG_INFO_TEMP_FILE")
        if watchdog is not None:
            destination = Path(watchdog)
            if destination == Path("/apertus/output") or ".." in destination.parts or not destination.is_relative_to(
                "/apertus/output"
            ):
                raise ValueError("NCCL watchdog output must be inside /apertus/output")
    if "gemm_tuning" in value:
        tuning = value["gemm_tuning"]
        if not isinstance(tuning, dict):
            raise ValueError("gemm_tuning must be a table")
        if any(k.startswith(GEMM_PREFIXES) for k in base_env):
            raise ValueError("gemm_tuning owns tuning library environment")
        mode = tuning.get("mode")
        if mode == "load-only":
            tables = tuning_tables(tuning)
            if set(tuning) != {"mode", *tables}:
                raise ValueError("load-only GEMM tuning requires both pinned library CSVs")
            if WGRAD_TABLE in tables and (value["procedure"]["kind"] != "cache_probe"
                                         or "legacy_cache_inputs_sha256" in value):
                raise ValueError("direct LM-head wgrad tuning requires a current cache probe")
            for kind in tables:
                record = tuning[kind]
                if (not isinstance(record, dict) or set(record) != {"path", "sha256"}
                        or not isinstance(record["path"], str) or not isinstance(record["sha256"], str)
                        or not re.fullmatch(r"[a-f0-9]{64}", record["sha256"])):
                    raise ValueError(f"{kind} requires a CSV path and SHA-256")
                path = (recipe / record["path"]).resolve()
                if (Path(record["path"]).is_absolute() or not path.is_relative_to((recipe.parent / "inputs").resolve())
                        or path.suffix != ".csv"):
                    raise ValueError(f"{kind} CSV must be in experiments/inputs")
                checked_table(path, record["sha256"])
                record["path"] = str(path)
        elif mode == "record":
            if (set(tuning) - {"mode", "te_run_count", "te_algo_count", "tunableop_duration_ms"}
                    or not all(type(tuning.get(k)) is int and tuning[k] > 0
                               for k in ("te_run_count", "te_algo_count"))
                    or ("tunableop_duration_ms" in tuning and
                        (type(tuning["tunableop_duration_ms"]) is not int or tuning["tunableop_duration_ms"] <= 0))):
                raise ValueError("invalid record-mode GEMM tuning settings")
        else:
            raise ValueError("gemm_tuning mode must be load-only or record")
    if "legacy_cache_inputs_sha256" in value:
        check_legacy_identity(value)


def check_legacy_identity(value):
    """Require an exact execution-input pin when reusing a historical adapter-3 key."""
    if (value["procedure"]["kind"] != "cache_probe"
            or not (value.get("execution_environment") or value.get("gemm_tuning"))
            or value["legacy_cache_inputs_sha256"] != identity_digest(value)):
        raise ValueError("historical adapter-3 execution input pin mismatch")


def checked_table(path, digest):
    """Read one bounded CSV and verify its exact bytes before use."""
    try:
        if not path.is_file() or not 0 < path.stat().st_size <= 2**20:
            raise ValueError(f"invalid GEMM table: {path}")
        data = path.read_bytes()
    except OSError as error:
        raise ValueError(f"unreadable GEMM table: {path}") from error
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"GEMM table checksum mismatch: {path}")
    return data


def freeze(value, run):
    """Copy load-only inputs to immutable run paths, without touching their originals."""
    tuning = value.get("gemm_tuning", {})
    if tuning.get("mode") != "load-only":
        return
    directory = run / "gemm-inputs"
    directory.mkdir()
    for kind, name in tuning_tables(tuning).items():
        record = tuning[kind]
        (directory / name).write_bytes(checked_table(Path(record["path"]), record["sha256"]))


def execution_environment(value, inherited):
    """Return managed variables to apply before Torch; reject undeclared ambient controls."""
    if WGRAD_ENV in inherited or WGRAD_ENV in value["environment"]:
        raise ValueError(f"{WGRAD_ENV} is set exclusively by the frozen direct wgrad table")
    if "execution_environment" not in value and "gemm_tuning" not in value:
        return {}
    base = value["environment"]
    selected = declared_execution_environment(value)
    for key in sorted(inherited):
        if key in EXECUTION_KEYS and inherited[key] not in (base.get(key), selected.get(key)):
            raise ValueError(f"unexpected inherited execution setting: {key}")
        if key.startswith(GEMM_PREFIXES) and ("gemm_tuning" in value or inherited[key] != base.get(key)):
            raise ValueError(f"unexpected inherited GEMM tuning setting: {key}")
    return selected


def gemm_environment(value, output, rank):
    """Describe the rank-private library environment without I/O."""
    tuning = value.get("gemm_tuning", {})
    if tuning.get("mode") == "load-only":
        directory = output / "tuned-gemm"
        env = {
            "PYTORCH_TUNABLEOP_ENABLED": "1", "PYTORCH_TUNABLEOP_TUNING": "0",
            "PYTORCH_TUNABLEOP_FILENAME": str(directory / f"tunableop-rank-{rank}-%d.csv"),
            "TE_HIPBLASLT_ALGO_LOAD": str(directory / f"te-algos-rank-{rank}.csv"),
        }
        if WGRAD_TABLE in tuning:
            env[WGRAD_ENV] = str(directory / f"lm-head-wgrad-hipblaslt-rank-{rank}.csv")
        return env
    if tuning.get("mode") == "record":
        env = {
            "TE_HIPBLASLT_TUNING_RUN_COUNT": str(tuning["te_run_count"]),
            "TE_HIPBLASLT_TUNING_ALGO_COUNT": str(tuning["te_algo_count"]),
            "TE_HIPBLASLT_ALGO_SAVE": str(output / "te-algos" / f"rank-{rank}.csv"),
        }
        if "tunableop_duration_ms" in tuning:
            env.update(PYTORCH_TUNABLEOP_ENABLED="1", PYTORCH_TUNABLEOP_TUNING="1",
                       PYTORCH_TUNABLEOP_MAX_TUNING_DURATION_MS=str(tuning["tunableop_duration_ms"]),
                       PYTORCH_TUNABLEOP_FILENAME=str(output / "tunableop" / f"rank-{rank}-%d.csv"))
        return env
    return {}


def prepare_gemm(value, run, output, rank, local_rank):
    """Verify frozen files and prepare rank-private files before starting training."""
    env = gemm_environment(value, output, rank)
    if not env:
        return env
    if value["gemm_tuning"]["mode"] == "load-only":
        files = {"tunableop": env["PYTORCH_TUNABLEOP_FILENAME"].replace("%d", str(local_rank)),
                 "hipblaslt": env["TE_HIPBLASLT_ALGO_LOAD"]}
        if WGRAD_ENV in env:
            files[WGRAD_TABLE] = env[WGRAD_ENV]
        for kind, name in tuning_tables(value["gemm_tuning"]).items():
            data = checked_table(run / "gemm-inputs" / name, value["gemm_tuning"][kind]["sha256"])
            path = Path(files[kind])
            path.parent.mkdir(exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
    else:
        for key in ("TE_HIPBLASLT_ALGO_SAVE", "PYTORCH_TUNABLEOP_FILENAME"):
            if key in env:
                Path(env[key]).parent.mkdir(exist_ok=True)
    return env


def require_warm_helpers(value, files):
    """Prevent a warm fused-wgrad run from compiling a missing native bridge."""
    if (WGRAD_TABLE in value.get("gemm_tuning", {})
            and f"helpers/{WGRAD_HELPER}" not in files):
        raise ValueError("warm direct wgrad requires the verified seed bridge; no rebuild")
