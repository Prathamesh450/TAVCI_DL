"""Local llama.cpp runtime identity helpers (no launch or inference side effects)."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path
from typing import Any, Iterable

LLAMA_CPP_BUILD_ID = "b12387-a956a852c"
SIDECAR_SCHEMA_VERSION = 3
MINIMUM_AVAILABLE_RAM_GIB = 4.0
MINIMUM_FREE_VRAM_GIB = 2.0

_RUNTIME_DLLS = (
    "llama-server-impl.dll", "llama-common.dll", "llama.dll", "mtmd.dll",
    "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "ggml-rpc.dll", "libomp.dll",
    "cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll",
)
_REQUIRED_LOADED_DLLS = frozenset({
    "llama-server-impl.dll", "llama-common.dll", "llama.dll", "mtmd.dll",
    "ggml.dll", "ggml-base.dll", "ggml-cuda.dll", "cublas64_13.dll", "cublasLt64_13.dll",
})


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).resolve(strict=True)
    if not resolved.is_file():
        raise ValueError(f"runtime identity path is not a file: {resolved}")
    stat = resolved.stat()
    return {"path": str(resolved), "name": resolved.name, "size_bytes": int(stat.st_size),
            "sha256": sha256_file(resolved)}


def log_record(path: str | Path) -> dict[str, Any]:
    record = file_record(path)
    return {"path": record["path"], "name": record["name"],
            "size_bytes": record["size_bytes"], "sha256": record["sha256"]}


def copy_file_snapshot(source_path: str | Path, destination_path: str | Path) -> dict[str, Any]:
    """Copy exactly the source size observed at open, without buffering the whole log."""
    source_path, destination_path = Path(source_path), Path(destination_path)
    expected_size = source_path.stat().st_size
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    remaining = expected_size
    with source_path.open("rb") as source, destination_path.open("xb") as destination:
        while remaining:
            block = source.read(min(1024 * 1024, remaining))
            if not block:
                raise OSError(f"startup log changed or truncated while snapshotting: {source_path}")
            destination.write(block)
            remaining -= len(block)
        destination.flush()
        os.fsync(destination.fileno())
    record = log_record(destination_path)
    if record["size_bytes"] != expected_size:
        raise OSError(f"startup log snapshot size mismatch: {destination_path}")
    return record


def _loaded_module_paths(pid: int) -> tuple[list[str], str]:
    try:
        import psutil
        rows = psutil.Process(int(pid)).memory_maps(grouped=False)
        paths = [str(row.path) for row in rows if getattr(row, "path", "") and str(row.path).lower().endswith(".dll")]
        return paths, "available"
    except Exception as exc:
        return [], f"unavailable:{type(exc).__name__}"


def collect_binary_component_identities(
    executable_path: str | Path,
    pid: int,
    *,
    loaded_paths: Iterable[str] | None = None,
    module_map_status: str | None = None,
) -> dict[str, Any]:
    """Hash known llama.cpp/CUDA DLLs and mark actual process mappings separately.

    When process module enumeration is unavailable, package-adjacent files may still
    be inventoried, but they are never reported as loaded.
    """
    executable = Path(executable_path).resolve(strict=True)
    if loaded_paths is None:
        paths, detected_status = _loaded_module_paths(pid)
        module_map_status = module_map_status or detected_status
    else:
        paths = [str(value) for value in loaded_paths]
        module_map_status = module_map_status or "fixture_or_supplied"
    by_name: dict[str, set[str]] = {}
    for value in paths:
        candidate = Path(value)
        by_name.setdefault(candidate.name.casefold(), set()).add(str(candidate.resolve()))

    rows: list[dict[str, Any]] = []
    for name in _RUNTIME_DLLS:
        loaded = sorted(by_name.get(name.casefold(), set()), key=str.casefold)
        candidates = loaded[:]
        if not candidates:
            for base in (executable.parent, executable.parent / "llama.cpp"):
                candidate = base / name
                if candidate.is_file():
                    candidates.append(str(candidate.resolve()))
                    break
        if len(candidates) > 1 and loaded:
            # More than one mapping for a single DLL basename is ambiguous. Preserve
            # every path so the consumer can fail closed instead of choosing one.
            pass
        for candidate_value in candidates or [None]:
            record: dict[str, Any] = {"name": name, "loaded": bool(loaded),
                                      "path": candidate_value, "size_bytes": None, "sha256": None}
            if candidate_value:
                candidate = Path(candidate_value)
                if candidate.is_file():
                    stat = candidate.stat()
                    record.update(size_bytes=int(stat.st_size), sha256=sha256_file(candidate))
            rows.append(record)
    return {"module_map_status": module_map_status, "modules": rows}


def validate_binary_component_inventory(inventory: Any, *, require_loaded: bool = True) -> list[str]:
    """Validate hashes and actual mapping of critical DLLs, without asserting placement."""
    issues: list[str] = []
    if not isinstance(inventory, dict) or not isinstance(inventory.get("modules"), list):
        return ["runtime DLL inventory is missing or malformed"]
    rows = inventory["modules"]
    by_name: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row, dict):
            issues.append("runtime DLL inventory contains a malformed row")
            continue
        by_name.setdefault(str(row.get("name", "")).casefold(), []).append(row)
        path_value, digest = row.get("path"), row.get("sha256")
        if path_value:
            path = Path(str(path_value))
            if not path.is_file():
                issues.append(f"runtime DLL file is missing: {row.get('name')}")
            elif not isinstance(digest, str) or sha256_file(path) != digest:
                issues.append(f"runtime DLL digest mismatch: {row.get('name')}")
        elif row.get("loaded") is True:
            issues.append(f"loaded runtime DLL has no path: {row.get('name')}")
    for name in sorted(_REQUIRED_LOADED_DLLS):
        entries = by_name.get(name.casefold(), [])
        if len(entries) != 1:
            issues.append(f"runtime DLL mapping must contain exactly one identity for {name}")
        elif require_loaded and entries[0].get("loaded") is not True:
            issues.append(f"required runtime DLL is not proven loaded: {name}")
    for name in ("cublas64_13.dll", "cublasLt64_13.dll", "cudart64_13.dll"):
        entries = by_name.get(name.casefold(), [])
        if len(entries) != 1 or not entries[0].get("path") or not entries[0].get("sha256"):
            issues.append(f"CUDA runtime component identity is unavailable: {name}")
    return issues


def query_server_build_id(base_url: str, timeout: float = 3.0) -> str | None:
    """Read llama-server's non-inference /props endpoint; never sends a prompt or image."""
    import urllib.request
    with urllib.request.urlopen(base_url.rstrip("/") + "/props", timeout=timeout) as response:
        body = json.load(response)
    value = body.get("build_info") if isinstance(body, dict) else None
    return value.strip() if isinstance(value, str) and value.strip() else None


def nvidia_resource_snapshot(executable: str | None = None) -> dict[str, Any]:
    """Return current host/GPU memory readings; unknown or malformed readings stay null."""
    try:
        import psutil
        vm = psutil.virtual_memory()
        host = {"available_gib": round(vm.available / 2**30, 3),
                "total_gib": round(vm.total / 2**30, 3)}
    except Exception:
        host = {"available_gib": None, "total_gib": None}
    binary = executable or shutil.which("nvidia-smi")
    gpu = {"name": None, "free_gib": None, "total_gib": None}
    if binary:
        try:
            result = subprocess.run([binary, "--id=0", "--query-gpu=name,memory.free,memory.total",
                                     "--format=csv,noheader,nounits"], capture_output=True,
                                    text=True, timeout=5, check=False, shell=False)
            if result.returncode == 0:
                lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
                if len(lines) == 1:
                    fields = [part.strip() for part in lines[0].split(",")]
                    if len(fields) == 3 and fields[0] and fields[1].isdigit() and fields[2].isdigit():
                        gpu = {"name": fields[0], "free_gib": round(int(fields[1]) / 1024, 3),
                               "total_gib": round(int(fields[2]) / 1024, 3)}
        except Exception:
            pass
    return {"host_ram": host, "gpu_vram": gpu}


def sidecar_log_hash_matches(sidecar: dict[str, Any], field: str) -> bool:
    """Check an immutable startup snapshot against its recorded size and SHA-256."""
    record = (sidecar.get("startup_log_snapshots") or {}).get(field)
    if not isinstance(record, dict):
        return False
    path = Path(str(record.get("path") or ""))
    try:
        stat = path.stat()
        return (path.is_file() and stat.st_size == record.get("size_bytes")
                and sha256_file(path) == record.get("sha256"))
    except (OSError, TypeError, ValueError):
        return False

