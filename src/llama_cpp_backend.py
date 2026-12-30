"""Lifecycle and OpenAI-compatible image adapter for a loopback llama.cpp server.

This module never downloads models or starts a server at import time. Models and their
mmproj files must be provisioned explicitly by the owner.
"""
from __future__ import annotations

import base64
import ctypes
import datetime
import hashlib
import json
import os
import re
import shutil
import socket
import subprocess
import threading
import time
import uuid
import urllib.error
import urllib.request
import weakref
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

from PIL import Image

from .vision_models import VisionLanguageModel
from .vision_types import VLMResponse, VLMUnavailable, VLMError
from .local_analyse_resource_policy import (POLICY_ID as LOCAL_STANDARD_ANALYSE_POLICY_ID,
    evaluate_request_resources, is_standard_qwen3b_server, load_policy as load_local_standard_analyse_policy)
from .llama_runtime_attestation import (LLAMA_CPP_BUILD_ID, MINIMUM_AVAILABLE_RAM_GIB,
    MINIMUM_FREE_VRAM_GIB, SIDECAR_SCHEMA_VERSION, collect_binary_component_identities,
    copy_file_snapshot, file_record, query_server_build_id, sha256_file)

HOST = "127.0.0.1"
_SERVER_POOL = {}
_SERVER_POOL_LOCK = threading.RLock()
_UI_LEASES = {}

# Standard CPU Qwen is intentionally single-image for visual operations. The
# structured caption extractor and optional deterministic-plan realization
# operation are text-only; all other operations must provide exactly one image.
_STANDARD_CPU_TEXT_ONLY_PURPOSES = frozenset({
    "development_structured_claim_extraction",
    "development_caption_realization",
    "caption_realization",
})


def _validate_standard_cpu_operation_images(purpose: str, image_count: int) -> None:
    """Enforce the image cardinality supported by each Standard CPU operation."""
    operation = str(purpose or "").strip()
    expected = 0 if operation in _STANDARD_CPU_TEXT_ONLY_PURPOSES else 1
    if image_count != expected:
        requirement = "no image" if expected == 0 else "exactly one image"
        raise VLMUnavailable(
            f"Standard CPU operation {operation or '<unspecified>'!r} requires {requirement}; "
            f"received {image_count}"
        )


def resolve_llama_server_executable(candidate: str | Path | None = None) -> Path:
    """Resolve an explicitly configured path or a bare executable name on PATH.

    An explicit path that does not exist is preserved as unresolved; it never
    silently falls back to a different binary found elsewhere on PATH.
    """
    value = str(candidate or "llama-server.exe").strip()
    path = Path(value).expanduser()
    has_path_component = path.is_absolute() or path.parent != Path(".") or "/" in value or "\\" in value
    if has_path_component:
        try:
            return path.resolve(strict=False)
        except (OSError, RuntimeError):
            return path
    resolved = shutil.which(value)
    return Path(resolved).resolve() if resolved else path.resolve(strict=False)

def acquire_ui_lease(server):
    token=str(__import__('uuid').uuid4())
    with _SERVER_POOL_LOCK: _UI_LEASES[token]=server.acquire()
    return token

def release_ui_lease(token):
    if not token:return False
    with _SERVER_POOL_LOCK: lease=_UI_LEASES.pop(token,None)
    if lease: lease.release(); return True
    return False

def ensure_session_server_lease(session, server, profile_key):
    """Idempotently bind a serializable session token to one selected GGUF profile."""
    if session.get("tavci_ui_lease_profile") == profile_key and session.get("tavci_ui_server_lease"):
        return session["tavci_ui_server_lease"], False
    release_ui_lease(session.pop("tavci_ui_server_lease",None))
    token=acquire_ui_lease(server)
    session["tavci_ui_server_lease"]=token; session["tavci_ui_lease_profile"]=profile_key
    return token, True

def release_session_server_lease(session):
    token=session.pop("tavci_ui_server_lease",None); session.pop("tavci_ui_lease_profile",None)
    return release_ui_lease(token)

def reconcile_session_server_profile(session, selected_profile):
    """Release the UI-owned lease whenever the active selection leaves its GGUF profile."""
    active = session.get("tavci_ui_lease_profile")
    if active and active != selected_profile:
        return release_session_server_lease(session)
    return False


def session_owns_server_lease(session, server, profile_key: str) -> bool:
    """Return whether this exact session holds a live lease for this server/profile."""
    token = session.get("tavci_ui_server_lease")
    if not token or session.get("tavci_ui_lease_profile") != profile_key:
        return False
    with _SERVER_POOL_LOCK:
        lease = _UI_LEASES.get(token)
        return bool(lease is not None and lease.server is server and not lease._released)


def _process_resource_usage(pid):
    """Measure llama-server RSS and GPU memory where the platform exposes it; unknown stays null."""
    rss_bytes = gpu_memory_mib = None
    if pid is None:
        return rss_bytes, gpu_memory_mib
    try:
        import psutil
        rss_bytes = int(psutil.Process(int(pid)).memory_info().rss)
    except Exception:
        pass
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi:
        try:
            result = subprocess.run([nvidia_smi, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                    capture_output=True, text=True, timeout=2, check=False)
            for line in result.stdout.splitlines():
                fields = [item.strip() for item in line.split(",")]
                if len(fields) >= 2 and fields[0].isdigit() and int(fields[0]) == int(pid):
                    gpu_memory_mib = int(float(fields[1]))
                    break
        except Exception:
            pass
    return rss_bytes, gpu_memory_mib


def _listener_process_info(port: int) -> dict:
    """Best-effort identity for the current IPv4 loopback listener on ``port``."""
    info = {"pid": None, "executable_path": None, "process_create_time_epoch": None,
            "cmdline": None, "host": HOST, "port": int(port), "listening": False,
            "rss_gib": None, "gpu_memory_mib": None, "inspection_status": "unavailable",
            "inspection_reason": "listener identity inspection has not completed",
            "identity_ambiguous": False}
    try:
        import psutil
        info["inspection_status"] = "available"
        info["inspection_reason"] = ""
        matches = []
        for connection in psutil.net_connections(kind="tcp"):
            address = connection.laddr
            if (connection.status == psutil.CONN_LISTEN and address
                    and int(address.port) == int(port) and address.ip == HOST):
                matches.append(connection)
        info["listening"] = bool(matches)
        if len(matches) > 1:
            info["identity_ambiguous"] = True
            info["inspection_reason"] = "multiple loopback listener records exist on the configured port"
            return info
        if matches:
            connection = matches[0]
            if connection.pid:
                info["pid"] = int(connection.pid)
                try:
                    process = psutil.Process(info["pid"])
                    info["executable_path"] = process.exe()
                    info["process_create_time_epoch"] = float(process.create_time())
                    info["cmdline"] = process.cmdline()
                    info["rss_gib"] = round(process.memory_info().rss / (1024 ** 3), 3)
                except Exception:
                    pass
                if int(port) == 8094:
                    info["gpu_memory_mib"] = None
                else:
                    _, info["gpu_memory_mib"] = _process_resource_usage(info["pid"])
    except Exception:
        info["inspection_status"] = "unavailable"
        info["inspection_reason"] = "could not inspect loopback listener identity"
        pass
    return info


def _manifest_file_record(path: Path) -> dict:
    """Return the recorded GGUF file digest, without implying a new hash calculation."""
    manifest = path.parent / "manifest.json"
    try:
        rows = json.loads(manifest.read_text(encoding="utf-8")).get("models", {}).values()
        for model in rows:
            for item in model.get("local_files", []):
                if Path(item.get("path", item.get("filename", ""))).name.casefold() == path.name.casefold():
                    return {"manifest": str(manifest), "recorded_sha256": item.get("local_sha256"),
                            "integrity_verified": item.get("integrity_verified"),
                            "trusted_digest_matched": item.get("trusted_digest_matched"),
                            "bytes_recorded": item.get("bytes")}
    except Exception:
        pass
    return {"manifest": str(manifest), "recorded_sha256": None, "integrity_verified": False,
            "trusted_digest_matched": None, "bytes_recorded": None}


def qwen_readiness_artifact_signature(asset_paths: Sequence[Path], runtime_dir: Path,
                                      explicit_attestation_path: Optional[str] = None) -> tuple:
    """Return cache identity for Qwen assets, sidecars and all attested logs.

    Size, mtime and ctime are included so a changed log cannot leave a cached
    CUDA placement decision in place. Explicit sidecars outside ``runtime_dir``
    and the log paths recorded inside them are included as well.
    """
    runtime_dir = Path(runtime_dir)
    sidecars = set(runtime_dir.glob("llama-qwen3b-*.runtime.json"))
    if explicit_attestation_path:
        sidecars.add(Path(explicit_attestation_path).expanduser().resolve())
    logs = set(runtime_dir.glob("llama-qwen3b-*.stdout.log"))
    logs.update(runtime_dir.glob("llama-qwen3b-*.stderr.log"))
    for sidecar in sidecars:
        try:
            record = json.loads(sidecar.read_text(encoding="utf-8-sig"))
            for field in ("stdout_log", "stderr_log"):
                if record.get(field):
                    logs.add(Path(str(record[field])).expanduser().resolve())
        except Exception:
            # The sidecar's own stat signature still invalidates the cache if
            # malformed content is corrected later.
            continue

    def stat_signature(paths) -> tuple:
        unique = {Path(path).expanduser().resolve() for path in paths}
        result = []
        for path in sorted(unique, key=lambda item: str(item).casefold()):
            try:
                stat = path.stat()
                result.append((str(path), int(stat.st_size), int(stat.st_mtime_ns),
                               int(getattr(stat, "st_ctime_ns", 0))))
            except OSError:
                result.append((str(path), None, None, None))
        return tuple(result)

    return (stat_signature(asset_paths), stat_signature(sidecars), stat_signature(logs))

def start_session_server(session, server, profile_key):
    """Start a selected server and undo a newly acquired UI lease on failure."""
    token, created = ensure_session_server_lease(session, server, profile_key)
    try:
        if not server.status()["running"]:
            server.start()
    except Exception:
        # LlamaCppServer.start owns cleanup of any process it partially created.
        # Release only the lease this action just acquired; other consumers retain theirs.
        if created and session.get("tavci_ui_server_lease") == token:
            release_session_server_lease(session)
        raise
    return token

def local_resource_snapshot():
    """Current measurements only; deliberately provides no llama.cpp fit estimate."""
    out={"host_ram_available_gib":None,"gpu_available":False,"gpu_vram_free_gib":None,
         "gpu_vram_total_gib":None,"torch_cuda_allocated_gib":None,"torch_cuda_reserved_gib":None}
    try:
        import psutil
        out["host_ram_available_gib"]=round(psutil.virtual_memory().available/2**30,2)
    except Exception: pass
    try:
        import torch
        if torch.cuda.is_available():
            free,total=torch.cuda.mem_get_info(0); out.update(gpu_available=True,gpu_vram_free_gib=round(free/2**30,2),gpu_vram_total_gib=round(total/2**30,2))
    except Exception: pass
    return out


def local_cpu_resource_snapshot(server_pid: int | None = None) -> dict:
    """Read host RAM and Windows commit telemetry without probing CUDA."""
    import psutil
    memory = psutil.virtual_memory()
    try:
        process_rss = int(psutil.Process().memory_info().rss)
    except Exception:
        process_rss = None
    windows_memory_load = system_commit_limit = system_commit_available = system_commit_used = None
    windows_memory_telemetry_error = None
    windows_memory_telemetry_winerror = None
    if os.name == "nt":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            status = MEMORYSTATUSEX()
            status.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
            if not kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                windows_memory_telemetry_winerror = int(ctypes.get_last_error())
                windows_memory_telemetry_error = (
                    f"GlobalMemoryStatusEx failed (Windows error {windows_memory_telemetry_winerror})")
            else:
                windows_memory_load = float(status.dwMemoryLoad)
                system_commit_limit = float(status.ullTotalPageFile) / (1024 ** 3)
                system_commit_available = float(status.ullAvailPageFile) / (1024 ** 3)
                system_commit_used = (100.0 * (1.0 - status.ullAvailPageFile / status.ullTotalPageFile)
                                      if status.ullTotalPageFile else None)
        except Exception as exc:
            windows_memory_telemetry_winerror = int(ctypes.get_last_error())
            windows_memory_telemetry_error = (
                f"GlobalMemoryStatusEx unavailable ({type(exc).__name__}; Windows error "
                f"{windows_memory_telemetry_winerror})")
    server_rss = None
    if server_pid is not None:
        try:
            server_rss = round(psutil.Process(int(server_pid)).memory_info().rss / (1024 ** 3), 3)
        except Exception:
            pass
    return {"host_ram_total_gib": round(memory.total / (1024 ** 3), 3),
            "host_ram_available_gib": round(memory.available / (1024 ** 3), 3),
            "process_rss_gib": round(process_rss / (1024 ** 3), 3) if process_rss is not None else None,
            "windows_memory_load_percent": windows_memory_load,
            "system_commit_limit_gib": system_commit_limit,
            "system_commit_available_gib": system_commit_available,
            "system_commit_used_percent": system_commit_used,
            "windows_memory_telemetry_error": windows_memory_telemetry_error,
            "windows_memory_telemetry_winerror": windows_memory_telemetry_winerror,
            "server_process_rss_gib": server_rss,
            "gpu_available": False, "gpu_vram_free_gib": None, "gpu_vram_total_gib": None,
            "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat()}

def shared_server(executable, model, mmproj, **options):
    """Return the process-owned server instance for one profile within this Python process."""
    executable = resolve_llama_server_executable(executable)
    key=(str(executable.resolve()),str(Path(model).resolve()),str(Path(mmproj).resolve()),
         HOST,int(options.get("port",8091)),int(options.get("context_size",2048)),
         int(options.get("gpu_layers",20)),bool(options.get("mmproj_offload",False)),
         int(options.get("parallel",1)),options.get("alias","tavci-local-vlm"),
         options.get("execution_mode", "cuda"), options.get("device"), options.get("mmproj_device"),
         bool(options.get("kv_offload", True)), options.get("threads"),
         options.get("batch_size"), options.get("ubatch_size"),
         float(options.get("startup_timeout",90.0)),bool(options.get("diagnostic_logging",False)))
    with _SERVER_POOL_LOCK:
        server=_SERVER_POOL.get(key)
        if server is None:
            server=LlamaCppServer(executable,model,mmproj,**options); _SERVER_POOL[key]=server
        return server


@dataclass(frozen=True)
class GGUFProfile:
    key: str
    original_model_id: str
    gguf_repo: str
    quantization: str = "Q4_K_M"
    model_file: str = ""
    mmproj_file: str = ""
    gguf_revision: str = ""
    original_revision: str = ""
    alias: str = ""
    family: str = ""
    gguf_commit: str = ""
    projector_quantization: str = "F16"
    context_size: int = 2048
    gpu_layers: int = 20
    mmproj_offload: bool = False
    parallel: int = 1
    experimental: bool = False
    execution_mode: str = "cuda"
    server_port: int = 8091
    device: Optional[str] = None
    mmproj_device: Optional[str] = None
    kv_offload: bool = True


GGUF_PROFILES = {
    "smolvlm": GGUFProfile("smolvlm", "HuggingFaceTB/SmolVLM-Instruct", "ggml-org/SmolVLM-Instruct-GGUF",
        model_file="SmolVLM-Instruct-Q4_K_M.gguf", mmproj_file="mmproj-SmolVLM-Instruct-Q8_0.gguf",
        original_revision="bb436dc36521da6d8cf80a8fdeb12e6b2e323f81", gpu_layers=99,
        alias="tavci-smolvlm", family="smolvlm", gguf_commit="e75618fdae83145c487f1b4d8115bb02a5b58ecc", projector_quantization="Q8_0"),
    "qwen2.5-vl-3b": GGUFProfile("qwen2.5-vl-3b", "Qwen/Qwen2.5-VL-3B-Instruct", "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
        model_file="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", mmproj_file="mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        original_revision="66285546d2b821cf421d4f5eb2576359d3770cd3", gpu_layers=99,
        mmproj_offload=True, parallel=1,
        alias="tavci-qwen2.5-vl-3b", family="qwen2.5-vl", gguf_commit="5037fcf163dd95d1e41d1974465f0898ed108ca2", projector_quantization="Q8_0"),
    "qwen2.5-vl-7b": GGUFProfile("qwen2.5-vl-7b", "Qwen/Qwen2.5-VL-7B-Instruct", "ggml-org/Qwen2.5-VL-7B-Instruct-GGUF",
        model_file="Qwen2.5-VL-7B-Instruct-Q4_K_M.gguf", mmproj_file="mmproj-Qwen2.5-VL-7B-Instruct-Q8_0.gguf",
        original_revision="cc594898137f460bfe9f0759e9844b3ce807cfb5", gpu_layers=12,
        alias="tavci-qwen2.5-vl-7b", family="qwen2.5-vl", gguf_commit="508edd0afaa66bb9e9f40587acc2184f02daf1f6", projector_quantization="Q8_0", experimental=True),
    "qwen2.5-vl-3b-cpu": GGUFProfile("qwen2.5-vl-3b-cpu", "Qwen/Qwen2.5-VL-3B-Instruct", "ggml-org/Qwen2.5-VL-3B-Instruct-GGUF",
        model_file="Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf", mmproj_file="mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf",
        original_revision="66285546d2b821cf421d4f5eb2576359d3770cd3", gpu_layers=0,
        mmproj_offload=False, parallel=1, alias="tavci-qwen2.5-vl-3b-cpu", family="qwen2.5-vl",
        gguf_commit="5037fcf163dd95d1e41d1974465f0898ed108ca2", projector_quantization="Q8_0",
        execution_mode="cpu", server_port=8094, device="none", mmproj_device="none", kv_offload=False),
}


class LlamaCppServer:
    def __init__(self, executable: Path, model: Path, mmproj: Path, *, port: int = 8091,
                 context_size: int = 2048, gpu_layers: int = 20, mmproj_offload: bool = False,
                 parallel: int = 1,
                 startup_timeout: float = 90.0, alias: str = "tavci-local-vlm",
                 diagnostic_logging: bool = False, execution_mode: str = "cuda",
                 device: Optional[str] = None, mmproj_device: Optional[str] = None,
                 kv_offload: bool = True, threads: Optional[int] = None,
                 batch_size: Optional[int] = None, ubatch_size: Optional[int] = None,
                 cpu_ram_working_set_gib: Optional[float] = None,
                 cpu_ram_floor_gib: float = 3.0):
        self.executable, self.model, self.mmproj = Path(executable), Path(model), Path(mmproj)
        self.port, self.context_size, self.gpu_layers = int(port), int(context_size), int(gpu_layers)
        self.mmproj_offload, self.parallel, self.startup_timeout = bool(mmproj_offload), int(parallel), startup_timeout
        self.execution_mode = str(execution_mode)
        self.device, self.mmproj_device = device, mmproj_device
        self.kv_offload = bool(kv_offload)
        self.threads = int(threads) if threads is not None else max(2, min(os.cpu_count() or 4, 8))
        self.batch_size, self.ubatch_size = batch_size, ubatch_size
        self.cpu_ram_working_set_gib = cpu_ram_working_set_gib
        self.cpu_ram_floor_gib = float(cpu_ram_floor_gib)
        self.diagnostic_logging = bool(diagnostic_logging)
        self.alias = alias
        self.process: Optional[subprocess.Popen] = None
        self.process_identity: Optional[dict] = None
        self._lock=threading.RLock(); self._leases=0
        self.inference_request_lock = threading.Lock()
        self.last_request_resource_telemetry: Optional[dict] = None
        self.effective_command_line: list[str] = []
        self.pre_start_resource_snapshot: dict = {}
        self.last_successful_cpu_image_smoke: Optional[dict] = None

    def acquire(self):
        with self._lock: self._leases+=1
        return _ServerLease(self)

    @property
    def base_url(self) -> str:
        return f"http://{HOST}:{self.port}"

    def command(self) -> list[str]:
        for f in (self.executable, self.model, self.mmproj):
            if not f.is_file():
                raise FileNotFoundError(f"required llama.cpp file not found: {f}")
        if self.model.stat().st_size < 1_000_000 or self.mmproj.stat().st_size < 1_000_000:
            raise ValueError("GGUF model and multimodal projector files look incomplete")
        if (not (1 <= self.port <= 65535) or not (256 <= self.context_size <= 32768)
                or not (0 <= self.gpu_layers <= 999) or not (1 <= self.parallel <= 64)):
            raise ValueError("port, context size, GPU layer count, or parallelism outside safe bounds")
        if not self.alias or any(c.isspace() for c in self.alias): raise ValueError("invalid model alias")
        if self.execution_mode == "cpu":
            if (self.gpu_layers != 0 or self.mmproj_offload or self.device != "none"
                    or self.mmproj_device != "none" or self.kv_offload or self.parallel != 1):
                raise ValueError("Standard CPU GGUF launch must use zero GPU layers, no KV/projector offload, device=none, and parallelism=1")
        elif self.execution_mode != "cuda":
            raise ValueError("unsupported llama.cpp execution mode")
        with socket.socket() as sock:
            if sock.connect_ex((HOST,self.port)) == 0: raise OSError(f"loopback port {self.port} is already occupied")
        for f in (self.model, self.mmproj):
            with f.open("rb") as stream:
                if stream.read(4) != b"GGUF": raise ValueError(f"not a GGUF file: {f}")
        command = [str(self.executable), "--host", HOST, "--port", str(self.port), "--model", str(self.model),
                "--mmproj", str(self.mmproj), "--ctx-size", str(self.context_size), "--n-gpu-layers",
                str(self.gpu_layers), "--parallel", str(self.parallel),
                "--threads", str(self.threads),
                "--alias", getattr(self, "alias", "tavci-local-vlm"),
                *( ["--mmproj-offload"] if self.mmproj_offload else ["--no-mmproj-offload"] )]
        if self.execution_mode == "cpu":
            command.extend(["--device", "none", "--mmproj-device", "none", "--no-kv-offload"])
        if self.batch_size is not None:
            command.extend(["--batch-size", str(int(self.batch_size))])
        if self.ubatch_size is not None:
            command.extend(["--ubatch-size", str(int(self.ubatch_size))])
        if self.diagnostic_logging:
            command.extend(["-lv", "5"])
        return command

    def start(self) -> None:
        with self._lock:
            if self.process is not None and self.process.poll() is None:
                raise RuntimeError("this TAVCI server is already running")
            self.stop()
            self.log_path = None
            self.stdout_log_path = None
            self.stderr_log_path = None
            self.stdout_capture_log_path = None
            self.stderr_capture_log_path = None
            self.attestation_path = None
            if self._is_standard_cpu_qwen3b_profile():
                self.last_successful_cpu_image_smoke = None
                self.post_model_load_resource_snapshot = None
            try:
                if self._is_standard_cpu_qwen3b_profile():
                    from .standard_cpu_policy import (evaluate_standard_cpu_resources,
                        estimate_cpu_gguf_working_set, load_cpu_gguf_profile,
                        verify_cpu_gguf_assets, verify_cpu_gguf_executable)
                    cpu_profile = load_cpu_gguf_profile()
                    executable_check = verify_cpu_gguf_executable(self.executable, cpu_profile)
                    if not executable_check.get("ready"):
                        raise RuntimeError("Standard CPU llama-server identity/capability check failed: "
                                           + str(executable_check.get("reason")))
                    assets_check = verify_cpu_gguf_assets(self.model, self.mmproj, cpu_profile)
                    if not assets_check.get("ready"):
                        raise RuntimeError("Standard CPU GGUF identity check failed: " + str(assets_check.get("reason")))
                    self.pre_start_resource_snapshot = local_cpu_resource_snapshot()
                    estimate = estimate_cpu_gguf_working_set(self.model, self.mmproj, cpu_profile)
                    self.cpu_ram_working_set_gib = estimate["estimated_cpu_working_set_gib"]
                    gate = evaluate_standard_cpu_resources(self.pre_start_resource_snapshot)
                    self.pre_start_resource_snapshot["cpu_gguf_estimate"] = estimate
                    self.pre_start_resource_snapshot["cpu_gguf_admission"] = gate
                    self.pre_start_resource_snapshot["cpu_executable_identity"] = executable_check
                    self.pre_start_resource_snapshot["cpu_asset_identities"] = assets_check
                    if not gate["ready"]:
                        raise RuntimeError("Standard CPU Qwen GGUF server start refused: " + "; ".join(gate["blockers"]))
                if self._is_qwen3b_launch_profile():
                    self.pre_start_resource_snapshot = local_resource_snapshot()
                    ram = self.pre_start_resource_snapshot.get("host_ram_available_gib")
                    vram = self.pre_start_resource_snapshot.get("gpu_vram_free_gib")
                    if ram is None or float(ram) < MINIMUM_AVAILABLE_RAM_GIB:
                        raise RuntimeError(f"server start refused: available host RAM {ram!r} GiB is below the unchanged {MINIMUM_AVAILABLE_RAM_GIB:.1f} GiB floor")
                    if (self.pre_start_resource_snapshot.get("gpu_available") is not True
                            or vram is None or float(vram) < MINIMUM_FREE_VRAM_GIB):
                        raise RuntimeError(f"server start refused: CUDA/VRAM reading {vram!r} GiB is unavailable or below the unchanged {MINIMUM_FREE_VRAM_GIB:.1f} GiB floor")
                command = self.command()
                self.effective_command_line = list(command)
                logdir = Path("results/llama_logs")
                logdir.mkdir(parents=True, exist_ok=True)
                stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S-%f")
                safe_alias = re.sub(r"[^A-Za-z0-9_.-]+", "-", self.alias)
                launch_id = f"{stamp}-{uuid.uuid4().hex}"
                stem = (f"llama-qwen3b-{launch_id}" if self._is_approved_qwen3b_profile()
                        else f"llama-{safe_alias}-{launch_id}")
                self.stdout_log_path = logdir / f"{stem}.stdout.log"
                self.stderr_log_path = logdir / f"{stem}.stderr.log"
                if self._is_approved_qwen3b_profile():
                    self.stdout_capture_log_path = logdir / f"{stem}.capture.stdout.log"
                    self.stderr_capture_log_path = logdir / f"{stem}.capture.stderr.log"
                else:
                    self.stdout_capture_log_path = self.stdout_log_path
                    self.stderr_capture_log_path = self.stderr_log_path
                # Keep log_path for existing UI/status consumers; stderr is the
                # channel where llama.cpp startup diagnostics commonly appear.
                self.log_path = self.stderr_capture_log_path
                self._stdout_log = self.stdout_capture_log_path.open("xb")
                self._stderr_log = self.stderr_capture_log_path.open("xb")
                self.process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=self._stdout_log,
                                                stderr=self._stderr_log, close_fds=True)
                self.process_identity = self._read_owned_process_identity()
                deadline = time.monotonic() + self.startup_timeout
                while time.monotonic() < deadline:
                    if self.process.poll() is not None:
                        code=self.process.returncode; log=self.log_path
                        raise RuntimeError(f"llama-server exited during startup (code {code}); log: {log}")
                    try:
                        with urllib.request.urlopen(self.base_url + "/health", timeout=1) as r:
                            if r.status == 200:
                                break
                    except (OSError, urllib.error.URLError):
                        time.sleep(.25)
                else:
                    raise TimeoutError(f"llama-server did not become healthy; log: {self.log_path}")
                if self._is_approved_qwen3b_profile():
                    with urllib.request.urlopen(self.base_url + "/v1/models", timeout=2) as response:
                        model_ids = [row.get("id") for row in json.load(response).get("data", [])]
                    if self.alias not in model_ids:
                        raise RuntimeError(f"healthy llama-server does not serve expected alias {self.alias!r}")
                    self._capture_qwen3b_startup_logs()
                    self._write_qwen3b_runtime_sidecar()
                elif self._is_standard_cpu_qwen3b_profile():
                    with urllib.request.urlopen(self.base_url + "/v1/models", timeout=2) as response:
                        model_ids = [row.get("id") for row in json.load(response).get("data", [])]
                    if self.alias not in model_ids:
                        raise RuntimeError(f"CPU llama-server does not serve the configured model alias {self.alias!r}")
                    listener = _listener_process_info(self.port)
                    owned = dict(self.process_identity or {})
                    if (listener.get("inspection_status") != "available" or not listener.get("listening")
                            or listener.get("pid") != owned.get("pid")
                            or listener.get("executable_path") != str(self.executable.resolve())
                            or listener.get("process_create_time_epoch") != owned.get("process_create_time_epoch")
                            or not self._cpu_commandline_valid(listener.get("cmdline"))):
                        raise RuntimeError("CPU llama-server listener identity/command line does not match the owned CPU-only launch")
                    post_load = local_cpu_resource_snapshot(self.process.pid)
                    self.post_model_load_resource_snapshot = post_load
                    from .standard_cpu_policy import evaluate_standard_cpu_request_resources
                    post_load_check = evaluate_standard_cpu_request_resources(
                        post_load, server_process_rss_gib=post_load.get("server_process_rss_gib"))
                    self.post_model_load_resource_snapshot["safety_check"] = post_load_check
                    if not post_load_check["ready"]:
                        raise RuntimeError("Standard CPU server loaded but measured OS resource safety check failed: "
                                           + "; ".join(post_load_check["blockers"]))
            except Exception as exc:
                # The lock covers validation through cleanup, so another starter cannot
                # adopt a half-initialized process or launch a duplicate.
                self.stop()
                if getattr(self,"log_path",None) and "log:" not in str(exc).lower():
                    raise RuntimeError(f"llama-server startup failed ({type(exc).__name__}): {exc}; log: {self.log_path}") from exc
                raise

    def _is_approved_qwen3b_profile(self) -> bool:
        return self._is_qwen3b_launch_profile() and self.port == 8091

    def _is_qwen3b_launch_profile(self) -> bool:
        """Recognize the pinned Qwen profile for resource gates on any isolated port."""
        return (self.alias == "tavci-qwen2.5-vl-3b"
                and self.context_size == 2048 and self.gpu_layers == 99
                and self.mmproj_offload is True and self.parallel == 1
                and self.model.name == "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
                and self.mmproj.name == "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf")

    def _is_standard_cpu_qwen3b_profile(self) -> bool:
        return (self.execution_mode == "cpu" and self.alias == "tavci-qwen2.5-vl-3b-cpu"
                and self.port == 8094 and self.context_size == 2048 and self.gpu_layers == 0
                and self.mmproj_offload is False and self.parallel == 1
                and self.device == "none" and self.mmproj_device == "none" and self.kv_offload is False
                and self.model.name == "Qwen2.5-VL-3B-Instruct-Q4_K_M.gguf"
                and self.mmproj.name == "mmproj-Qwen2.5-VL-3B-Instruct-Q8_0.gguf")

    def _cpu_commandline_valid(self, command_line: Any) -> bool:
        if not isinstance(command_line, list):
            return False
        args = [str(part) for part in command_line]
        pairs = (("--device", "none"), ("--mmproj-device", "none"),
                 ("--n-gpu-layers", "0"), ("--parallel", "1"),
                 ("--ctx-size", str(self.context_size)), ("--port", str(self.port)),
                 ("--host", HOST), ("--alias", self.alias),
                 ("--model", str(self.model)), ("--mmproj", str(self.mmproj)))
        return (all(any(args[index:index + 2] == [flag, value] for index in range(len(args) - 1))
                    for flag, value in pairs)
                and "--no-mmproj-offload" in args and "--no-kv-offload" in args
                and "--mmproj-offload" not in args)

    def cpu_endpoint_readiness(self, listener: Optional[dict] = None) -> dict:
        """Verify an owned Standard CPU process, its launch profile, health and alias without inference."""
        if not self._is_standard_cpu_qwen3b_profile():
            return {"ready": False, "reason": "server does not match the registered Standard CPU Qwen profile"}
        if self.process is None or self.process.poll() is not None:
            return {"ready": False, "reason": "Standard CPU Qwen server process is not running"}
        listener = listener or _listener_process_info(self.port)
        identity = self.process_identity or {}
        exact_owner = bool(listener.get("inspection_status") == "available" and listener.get("listening")
            and listener.get("pid") == identity.get("pid") == self.process.pid
            and listener.get("process_create_time_epoch") == identity.get("process_create_time_epoch")
            and str(listener.get("executable_path", "")).casefold() == str(self.executable.resolve()).casefold()
            and self._cpu_commandline_valid(listener.get("cmdline")))
        if not exact_owner:
            return {"ready": False, "reason": "Standard CPU listener is not the exact owned process and CPU-only command"}
        try:
            with urllib.request.urlopen(self.base_url + "/health", timeout=2) as response:
                if not 200 <= int(getattr(response, "status", 200)) < 300:
                    return {"ready": False, "reason": "Standard CPU health endpoint returned a non-success status"}
            with urllib.request.urlopen(self.base_url + "/v1/models", timeout=2) as response:
                model_ids = [row.get("id") for row in json.load(response).get("data", [])]
            if self.alias not in model_ids:
                return {"ready": False, "reason": f"healthy endpoint serves a different model alias; expected {self.alias!r}"}
        except Exception as exc:
            return {"ready": False, "reason": f"Standard CPU endpoint health/alias check failed: {type(exc).__name__}"}
        return {"ready": True, "reason": "owned CPU-only process, healthy endpoint and configured alias verified",
                "pid": self.process.pid, "alias": self.alias, "endpoint_url": self.base_url}

    def _capture_qwen3b_startup_logs(self) -> None:
        """Freeze bounded byte snapshots after server health/alias checks succeed."""
        if not self.stdout_capture_log_path or not self.stderr_capture_log_path:
            raise RuntimeError("cannot establish raw startup output capture paths")
        for handle_name in ("_stdout_log", "_stderr_log"):
            handle = getattr(self, handle_name, None)
            if handle:
                handle.flush()
        copy_file_snapshot(self.stdout_capture_log_path, self.stdout_log_path)
        copy_file_snapshot(self.stderr_capture_log_path, self.stderr_log_path)
        self.log_path = self.stderr_log_path

    def _read_owned_process_identity(self) -> Optional[dict]:
        """Read the exact live child identity held by this Popen handle."""
        process = self.process
        if process is None or process.poll() is not None:
            return None
        try:
            pid = int(process.pid)
            if pid <= 0:
                return None
        except (TypeError, ValueError, OverflowError):
            # Test doubles and unusual process wrappers may not expose a native
            # PID. The server may still be health-checked by its caller, but
            # lifecycle Stop remains unavailable until identity is established.
            return None
        try:
            import psutil
            observed = psutil.Process(pid)
            return {"pid": pid,
                    "executable_path": str(Path(observed.exe()).resolve()),
                    "process_create_time_epoch": float(observed.create_time())}
        except Exception:
            # Keep the Popen PID and configured binary for diagnostics, but the
            # missing creation time keeps lifecycle identity unverified.
            return {"pid": pid, "executable_path": str(self.executable.resolve()),
                    "process_create_time_epoch": None}

    def _write_qwen3b_runtime_sidecar(self) -> None:
        """Record process, asset, dependency, startup-log and resource identity.

        Requested settings are distinct from runtime placement. This sidecar does
        not attest CUDA initialization or projector placement by itself.
        """
        if not self._is_approved_qwen3b_profile() or self.process is None:
            raise RuntimeError("refusing to create CUDA runtime sidecar for a non-approved Qwen3B launch profile")
        try:
            import psutil
            process = psutil.Process(int(self.process.pid))
            create_time = float(process.create_time())
        except Exception as exc:
            raise RuntimeError(f"cannot establish live llama-server process identity for runtime sidecar: {exc}") from exc
        if not self.stdout_log_path or not self.stderr_log_path or not self.stdout_capture_log_path or not self.stderr_capture_log_path:
            raise RuntimeError("cannot establish timestamped llama-server log identity")
        stem = self.stderr_log_path.name.removesuffix(".stderr.log")
        if not stem.startswith("llama-qwen3b-"):
            raise RuntimeError("runtime log names do not match the approved Qwen3B profile")
        exe_record = file_record(self.executable)
        model_record = file_record(self.model)
        projector_record = file_record(self.mmproj)
        stdout_record = file_record(self.stdout_log_path)
        stderr_record = file_record(self.stderr_log_path)
        post_resources = local_resource_snapshot()
        runtime_modules = collect_binary_component_identities(self.executable, int(self.process.pid))
        try:
            build_id = query_server_build_id(self.base_url)
        except Exception:
            build_id = None
        if build_id and build_id != LLAMA_CPP_BUILD_ID:
            raise RuntimeError(f"running llama.cpp build {build_id!r} differs from reviewed build {LLAMA_CPP_BUILD_ID!r}")
        launch_id = stem.removeprefix("llama-qwen3b-")
        self.attestation_path = self.stderr_log_path.with_name(f"{stem}.runtime.json")
        payload = {
            "schema_version": SIDECAR_SCHEMA_VERSION,
            "launch_id": launch_id,
            "started_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "server_pid": int(self.process.pid),
            "process_create_time_epoch": create_time,
            "executable_path": exe_record["path"], "executable_sha256": exe_record["sha256"],
            "server_build_id": build_id,
            "host": HOST, "port": self.port, "alias": self.alias,
            "model_path": model_record["path"], "model_sha256": model_record["sha256"],
            "model_size_bytes": model_record["size_bytes"],
            "projector_path": projector_record["path"], "projector_sha256": projector_record["sha256"],
            "projector_size_bytes": projector_record["size_bytes"],
            "context_size": self.context_size, "gpu_layers_requested": self.gpu_layers,
            "mmproj_offload_requested": self.mmproj_offload, "parallel": self.parallel,
            "effective_command_line": list(self.effective_command_line),
            "diagnostic_logging": {"enabled": self.diagnostic_logging,
                                   "verbosity": 5 if self.diagnostic_logging else None,
                                   "arguments": ["-lv", "5"] if self.diagnostic_logging else []},
            "stdout_log": str(self.stdout_log_path.resolve()),
            "stderr_log": str(self.stderr_log_path.resolve()),
            "stdout_capture_log": str(self.stdout_capture_log_path.resolve()),
            "stderr_capture_log": str(self.stderr_capture_log_path.resolve()),
            "startup_log_snapshots": {"stdout": stdout_record, "stderr": stderr_record},
            "binary_component_inventory": runtime_modules,
            "resources": {"pre_launch": self.pre_start_resource_snapshot,
                          "post_model_load": post_resources,
                          "required_floors": {"host_ram_available_gib": MINIMUM_AVAILABLE_RAM_GIB,
                                               "gpu_vram_free_gib": MINIMUM_FREE_VRAM_GIB}},
            "placement_attestation": {"cuda_initialization": "not_attested_by_launcher",
                                      "model_layer_placement": "not_attested_by_launcher",
                                      "projector_placement": "not_attested_by_launcher"},
        }
        temporary = self.attestation_path.with_suffix(self.attestation_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        temporary.replace(self.attestation_path)

    def stop(self, timeout: float = 10.0) -> None:
        with self._lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=timeout)
                except subprocess.TimeoutExpired:
                    self.process.kill(); self.process.wait(timeout=3)
            self.process = None
            self.process_identity = None
            for attribute in ("_stdout_log", "_stderr_log", "_log"):
                handle = getattr(self, attribute, None)
                if handle:
                    handle.close()
                    setattr(self, attribute, None)

    def status(self) -> dict:
        pid = self.process.pid if self.process and self.process.poll() is None else None
        numeric_pid = pid if isinstance(pid, int) and not isinstance(pid, bool) and pid > 0 else None
        if numeric_pid is not None and (not self.process_identity or self.process_identity.get("pid") != numeric_pid):
            self.process_identity = self._read_owned_process_identity()
        if self.execution_mode == "cpu":
            try:
                import psutil
                rss_bytes = int(psutil.Process(numeric_pid).memory_info().rss) if numeric_pid else None
            except Exception:
                rss_bytes = None
            gpu_memory_mib = None
        else:
            rss_bytes, gpu_memory_mib = _process_resource_usage(numeric_pid)
        return {"running": bool(pid),
                "pid": pid,
                "process_identity": dict(self.process_identity) if self.process_identity else None,
                "process_rss_bytes": rss_bytes,
                "process_rss_gib": round(rss_bytes / (1024 ** 3), 3) if rss_bytes is not None else None,
                "process_gpu_memory_mib": gpu_memory_mib,
                "host": HOST, "port": self.port, "model": str(self.model), "mmproj": str(self.mmproj),
                "execution_mode": self.execution_mode, "device": self.device,
                "mmproj_device": self.mmproj_device, "kv_offload_requested": self.kv_offload,
                "post_model_load_resources": getattr(self, "post_model_load_resource_snapshot", None),
                "last_successful_cpu_image_smoke": getattr(self, "last_successful_cpu_image_smoke", None),
                "context_size": self.context_size, "gpu_layers_requested": self.gpu_layers,
                "mmproj_offload_requested": self.mmproj_offload, "parallel": self.parallel,
                "model_bytes": self.model.stat().st_size if self.model.is_file() else None,
                "mmproj_bytes": self.mmproj.stat().st_size if self.mmproj.is_file() else None,
                "leases":self._leases,"log_path":str(getattr(self,"log_path",""))}

    def release(self) -> None:
        with self._lock:
            if self._leases: self._leases-=1
            if self._leases==0: self.stop()


class _ServerLease:
    def __init__(self, server): self.server=server; self._released=False; self._lock=threading.Lock()
    def release(self):
        with self._lock:
            if self._released:return
            self._released=True
        self.server.release()


class LlamaCppVLM(VisionLanguageModel):
    """VLM adapter for llama-server /v1/chat/completions; uses no external API."""
    provider, remote, local = "llama.cpp-local", False, True
    def __init__(self, server: LlamaCppServer, model_id: str, *, family: Optional[str] = None, timeout: float = 180.0):
        self.server, self.model_id, self.timeout = server, model_id, timeout
        self._lease=server.acquire()
        self._finalizer=weakref.finalize(self,self._lease.release)
        self.family = family or ("qwen2.5-vl" if "qwen" in model_id.lower() else "smolvlm")
        self.capabilities = frozenset({"caption", "vqa", "json", "multi_image", "ocr"})
        self.attach_existing_server = False
    def available(self):
        owned_running = bool(self.server.process and self.server.process.poll() is None)
        if owned_running or self.attach_existing_server:
            try:
                if self.server.execution_mode == "cpu":
                    readiness = self.server.cpu_endpoint_readiness()
                    if not readiness.get("ready"):
                        return False, readiness.get("reason", "Standard CPU endpoint is not ready")
                    return True, ""
                with urllib.request.urlopen(self.server.base_url+"/health",timeout=1):
                    with urllib.request.urlopen(self.server.base_url+"/v1/models",timeout=1) as r:
                        models=json.load(r).get("data",[])
                if any(m.get("id")==self.server.alias for m in models): return True, ""
                return False, "llama.cpp is healthy but serves a different model alias"
            except Exception as exc: return False, f"llama.cpp health check failed: {exc}"
        return False, "llama.cpp server is not running; start the local server explicitly"
    def attach_to_existing_server(self):
        """Permit attaching to a verified existing loopback endpoint; never starts a server."""
        self.attach_existing_server = True
        ok, reason = self.available()
        if not ok:
            self.attach_existing_server = False
            raise VLMUnavailable(reason)
        return {"attached": True, "server_started_by_this_process": False,
                "host": HOST, "port": self.server.port, "alias": self.server.alias}
    def unload(self):
        self._lease.release()
    def describe(self):
        status = self.server.status()
        available, reason = self.available()
        current_listener = _listener_process_info(self.server.port)
        owned_pid = status.get("pid")
        listener = ({"pid": owned_pid, "executable_path": str(self.server.executable),
                     "rss_gib": status.get("process_rss_gib"),
                     "gpu_memory_mib": status.get("process_gpu_memory_mib")}
                    if owned_pid else _listener_process_info(self.server.port) if available else {})
        last = getattr(self, "last_inference_process", None)
        process_pid = listener.get("pid") or (last or {}).get("pid")
        process_running = bool(listener.get("pid"))
        if available:
            availability_note = "healthy loopback server with expected alias"
        elif last:
            availability_note = "server served a successful inference; it was unavailable at the final export snapshot"
        else:
            availability_note = reason
        pid_note = ("live loopback listener PID found via psutil" if listener.get("pid") else
                    "PID retained from the last successful inference; current listener PID is unavailable"
                    if last and last.get("pid") else
                    "PID unavailable: psutil could not attribute the healthy loopback listener" if available else
                    "no live PID snapshot was available")
        sidecar_path = (getattr(self.server, "attestation_path", None)
                        or os.environ.get("EAIC_LLAMA_SERVER_ATTESTATION"))
        sidecar = {}
        if not sidecar_path and current_listener.get("pid"):
            runtime_dir = Path("results/llama_logs")
            matching = []
            for candidate in runtime_dir.glob("llama-qwen3b-*.runtime.json"):
                try:
                    data = json.loads(candidate.read_text(encoding="utf-8-sig"))
                    if int(data.get("server_pid", -1)) == int(current_listener["pid"]):
                        matching.append(candidate)
                except Exception:
                    continue
            if len(matching) == 1:
                sidecar_path = matching[0]
        if sidecar_path:
            try:
                sidecar = json.loads(Path(sidecar_path).expanduser().resolve().read_text(encoding="utf-8-sig"))
            except Exception:
                sidecar = {}
        profile = {"host": HOST, "port": self.server.port, "alias": self.server.alias,
                   "model_path": str(self.server.model), "projector_path": str(self.server.mmproj),
                   "context_size": self.server.context_size, "gpu_layers_requested": self.server.gpu_layers,
                   "mmproj_offload_requested": self.server.mmproj_offload, "parallel": self.server.parallel,
                   "diagnostic_logging": bool(self.server.diagnostic_logging)}
        return {"provider": self.provider, "model_id": self.model_id, "family": self.family,
                "remote": False, "simulated": False, "capabilities": sorted(self.capabilities),
                "current_listener": current_listener,
                "backend_process": {"pid": process_pid, "running": bool(available or process_running or owned_pid),
                                    "owned_by_this_process": bool(owned_pid and owned_pid == process_pid),
                                    "pid_note": pid_note,
                                    "executable_path": listener.get("executable_path") or (last or {}).get("executable_path"),
                                    "availability_note": availability_note,
                                    "rss_gib": listener.get("rss_gib") or (last or {}).get("rss_gib"),
                                    "gpu_memory_mib": listener.get("gpu_memory_mib") if listener.get("gpu_memory_mib") is not None else (last or {}).get("gpu_memory_mib"),
                                    "last_successful_inference_utc": (last or {}).get("captured_at_utc"),
                                    "last_inference_process": last,
                                    "last_request_resource_telemetry": getattr(self.server, "last_request_resource_telemetry", None),
                                    "launch_profile": profile,
                                     "runtime_attestation": sidecar,
                                    "model_file": {"path": str(self.server.model), **_manifest_file_record(self.server.model)},
                                    "projector_file": {"path": str(self.server.mmproj), **_manifest_file_record(self.server.mmproj)},
                                    "measurement_note": "External listener PID is discovered best-effort with psutil; RSS via psutil and per-process GPU memory via nvidia-smi. Null means unavailable. File hashes are read from the GGUF manifest, not recalculated for this run."}}
    def _current_standard_request_snapshot(self) -> dict:
        server_pid = (self.server.process.pid if self.server.process is not None
                      and self.server.process.poll() is None else None)
        snapshot = (local_cpu_resource_snapshot(server_pid) if self.server.execution_mode == "cpu"
                    else local_resource_snapshot())
        return snapshot

    def generate(self, images: Sequence[Image.Image], prompt: str, *, system=None, max_tokens=300,
                 json_mode=False, temperature=None, purpose="") -> VLMResponse:
        cpu_guarded = bool(self.server.execution_mode == "cpu" and self.server._is_standard_cpu_qwen3b_profile())
        try:
            guarded = is_standard_qwen3b_server(self.server) if not cpu_guarded else False
        except Exception as exc:
            raise VLMUnavailable(f"local Qwen request resource policy failed closed: {type(exc).__name__}") from exc
        guarded = bool(guarded or cpu_guarded)
        request_lock = getattr(self.server, "inference_request_lock", None) if guarded else None
        acquired = False
        policy = None
        evaluate = None
        telemetry = {"policy_id": ("tavci-standard-cpu-nonresearch-v1" if cpu_guarded else LOCAL_STANDARD_ANALYSE_POLICY_ID),
                     "request_status": "not_started"} if guarded else None
        if guarded:
            if request_lock is None or not request_lock.acquire(blocking=False):
                raise VLMUnavailable("local Qwen request refused: the single in-flight inference slot is occupied")
            acquired = True
            try:
                if cpu_guarded:
                    from .standard_cpu_policy import (load_policy as load_cpu_policy,
                        evaluate_standard_cpu_request_resources)
                    policy = load_cpu_policy()
                    evaluate = lambda snap: evaluate_standard_cpu_request_resources(
                        snap, server_process_rss_gib=snap.get("server_process_rss_gib"), policy=policy)
                    _validate_standard_cpu_operation_images(purpose, len(images))
                    readiness = self.server.cpu_endpoint_readiness()
                    if not readiness.get("ready"):
                        raise VLMUnavailable("Standard CPU Qwen request refused: " + str(readiness.get("reason")))
                    # The process-bound generated-image smoke is an optional
                    # troubleshooting action, not a prerequisite for standard
                    # analysis. Runtime ownership, endpoint identity, verified
                    # assets and the fresh request RAM gate remain mandatory.
                else:
                    policy = load_local_standard_analyse_policy()
                    evaluate = lambda snap: evaluate_request_resources(snap, policy=policy)
                before = self._current_standard_request_snapshot()
                before_check = evaluate(before)
                telemetry["before_request"] = {**before, "check": before_check}
                if not before_check["ready"]:
                    raise VLMUnavailable("local Qwen request refused before inference: " + "; ".join(before_check["blockers"]))
            except Exception as exc:
                telemetry["request_status"] = "rejected_preflight"
                telemetry["error_type"] = type(exc).__name__
                try:
                    after = self._current_standard_request_snapshot()
                    telemetry["after_request"] = {**after, "check": evaluate(after) if evaluate else {"ready": False, "blockers": ["request resource policy could not be initialized"]}}
                except Exception as sample_exc:
                    telemetry["after_request"] = {"check": {"ready": False,
                        "blockers": [f"post-rejection resource sample failed: {type(sample_exc).__name__}"]}}
                self.server.last_request_resource_telemetry = telemetry
                request_lock.release()
                acquired = False
                if isinstance(exc, VLMUnavailable):
                    raise
                raise VLMUnavailable(f"local Qwen request resource policy failed closed: {type(exc).__name__}") from exc

        try:
            ok, reason = self.available()
            if not ok:
                raise VLMUnavailable(reason)
            content = [{"type":"text", "text": prompt + (" Return only valid JSON." if json_mode else "")}]
            for image in images:
                import io
                b=io.BytesIO(); image.convert("RGB").save(b,format="PNG")
                content.append({"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(b.getvalue()).decode("ascii")}})
            messages=[]
            if system: messages.append({"role":"system","content":system})
            messages.append({"role":"user","content":content})
            payload={"model":self.server.alias,"messages":messages,"max_tokens":int(max_tokens),"temperature":temperature or 0}
            if json_mode: payload["response_format"]={"type":"json_object"}
            data=json.dumps(payload).encode()
            req=urllib.request.Request(self.server.base_url+"/v1/chat/completions",data=data,headers={"Content-Type":"application/json"})
            if guarded:
                pre_send = self._current_standard_request_snapshot()
                pre_send_check = evaluate(pre_send)
                telemetry["immediately_before_request"] = {**pre_send, "check": pre_send_check}
                if not pre_send_check["ready"]:
                    raise VLMUnavailable("local Qwen request refused immediately before inference: " + "; ".join(pre_send_check["blockers"]))
            t=time.perf_counter()
            try:
                with urllib.request.urlopen(req,timeout=self.timeout) as response: payload=json.load(response)
                text=payload["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as exc:
                # Retain the server's bounded diagnostic response. Do not log
                # or echo the request body, which may contain image bytes.
                try:
                    error_body = exc.read(2048).decode("utf-8", errors="replace").strip()
                except Exception:
                    error_body = ""
                detail = f"HTTP {exc.code}"
                if error_body:
                    detail += f": {error_body[:1200]}"
                if guarded:
                    telemetry["request_status"] = "failed_no_retry"
                    telemetry["error_type"] = "HTTPError"
                    telemetry["http_status"] = int(exc.code)
                    telemetry["http_error_body"] = error_body[:1200] or None
                raise VLMUnavailable(f"llama.cpp local inference failed: {detail}") from exc
            except Exception as exc:
                if guarded:
                    telemetry["request_status"] = "failed_no_retry"
                    telemetry["error_type"] = type(exc).__name__
                raise VLMUnavailable(f"llama.cpp local inference failed: {exc}") from exc
            process_info = _listener_process_info(self.server.port)
            process_info["captured_at_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
            process_info["alias"] = self.server.alias
            self.last_inference_process = process_info
            if cpu_guarded and purpose == "standard_cpu_image_smoke":
                from .standard_cpu_policy import file_sha256
                identity = self.server.process_identity or {}
                self.server.last_successful_cpu_image_smoke = {
                    "status": "success", "provider": "llama.cpp-local-cpu", "remote": False,
                    "model_alias": self.server.alias, "pid": identity.get("pid"),
                    "process_create_time_epoch": identity.get("process_create_time_epoch"),
                    "executable_sha256": file_sha256(self.server.executable),
                    "model_sha256": file_sha256(self.server.model),
                    "projector_sha256": file_sha256(self.server.mmproj),
                    "captured_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                    "response_sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
                    "response_text": text,
                    "request_count": 1, "automatic_retry": False}
            if guarded:
                telemetry["request_status"] = "success"
            return VLMResponse(text=text,model_id=self.model_id,provider=self.provider,latency_ms=(time.perf_counter()-t)*1000,family=self.family)
        except Exception as exc:
            if guarded and telemetry.get("request_status") == "not_started":
                telemetry["request_status"] = "failed_no_retry"
                telemetry["error_type"] = type(exc).__name__
            raise
        finally:
            if guarded and acquired:
                try:
                    after = self._current_standard_request_snapshot()
                    after_check = evaluate(after) if evaluate else {"ready": False, "blockers": ["request resource policy could not be initialized"]}
                    telemetry["after_request"] = {**after, "check": after_check}
                    if cpu_guarded and purpose == "standard_cpu_image_smoke" and not after_check.get("ready"):
                        self.server.last_successful_cpu_image_smoke = None
                except Exception as exc:
                    telemetry["after_request"] = {"check": {"ready": False,
                        "blockers": [f"post-request resource sample failed: {type(exc).__name__}"]}}
                self.server.last_request_resource_telemetry = telemetry
                request_lock.release()

    def _generate(self, images, prompt, system, max_tokens, json_mode, temperature):
        return self.generate(images,prompt,system=system,max_tokens=max_tokens,json_mode=json_mode,temperature=temperature)
