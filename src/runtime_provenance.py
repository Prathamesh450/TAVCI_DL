"""Sanitized runtime provenance helpers for reproducible TAVCI runs.

These helpers only describe the active Python process, its selected backend, and
explicitly supplied runtime attestation. They never start a server or load a model.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Mapping

SCHEMA_V1 = "tavci-runtime-provenance-v1"
SCHEMA = "tavci-runtime-provenance-v2"
DISTRIBUTIONS = {
    "torch": ("torch",), "torchvision": ("torchvision",),
    "transformers": ("transformers",), "tokenizers": ("tokenizers",),
    "huggingface_hub": ("huggingface-hub",), "accelerate": ("accelerate",),
    "Pillow": ("Pillow",), "numpy": ("numpy",),
    "opencv": ("opencv-python", "opencv-python-headless"),
    "bitsandbytes": ("bitsandbytes",),
}


def collect_software_snapshot() -> dict[str, Any]:
    """Return actual installed versions and non-identifying OS/Python details."""
    packages: dict[str, str | None] = {}
    for label, distributions in DISTRIBUTIONS.items():
        version = None
        for distribution in distributions:
            try:
                version = importlib.metadata.version(distribution)
                break
            except importlib.metadata.PackageNotFoundError:
                continue
        packages[label] = version
    try:
        import torch
        torch_cuda = getattr(getattr(torch, "version", None), "cuda", None)
    except Exception:
        torch_cuda = None
    return {
        "python": {"version": sys.version.split()[0], "implementation": platform.python_implementation()},
        "os": {"system": platform.system(), "release": platform.release(), "machine": platform.machine()},
        "packages": packages,
        "cuda_runtime": {"pytorch_compiled_cuda_version": torch_cuda},
    }


def nvidia_smi_identity() -> dict[str, Any]:
    """Query public GPU model/driver fields when nvidia-smi is already available."""
    executable = shutil.which("nvidia-smi")
    if not executable:
        return {"status": "unavailable", "devices": []}
    try:
        result = subprocess.run([executable, "--query-gpu=name,driver_version,compute_cap",
                                 "--format=csv,noheader"], capture_output=True, text=True,
                                timeout=5, check=False, shell=False)
    except Exception:
        return {"status": "unavailable", "devices": []}
    if result.returncode != 0:
        return {"status": "unavailable", "devices": []}
    devices = []
    for line in result.stdout.splitlines():
        fields = [part.strip() for part in line.split(",")]
        if len(fields) != 3 or any(not part for part in fields):
            return {"status": "unavailable", "devices": []}
        devices.append({"name": fields[0], "driver_version": fields[1], "compute_capability": fields[2]})
    if not devices:
        return {"status": "unavailable", "devices": []}
    return {"status": "available", "devices": devices}


def _sha256_if_file(value: Any) -> tuple[str | None, str | None]:
    if not value:
        return None, None
    path = Path(str(value))
    if not path.is_file():
        return path.name or None, None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return path.name, digest.hexdigest()


def collect_runtime_provenance(*, backend_description: Mapping[str, Any] | None = None,
                                cuda_runtime_evidence: Mapping[str, Any] | None = None,
                                resource_snapshot: Mapping[str, Any] | None = None,
                                gpu_identity: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Build the safe runtime record; requested placement never implies actual placement."""
    details = dict(backend_description or {})
    process = details.get("backend_process") or {}
    listener = details.get("current_listener") or {}
    profile = process.get("launch_profile") or {}
    executable_path = process.get("executable_path") or listener.get("executable_path")
    executable_name, executable_sha = _sha256_if_file(executable_path)
    provider = str(details.get("provider") or "unknown")
    runtime_attestation = process.get("runtime_attestation") or {}
    binary_inventory = runtime_attestation.get("binary_component_inventory") or {}
    binary_components = []
    for row in binary_inventory.get("modules", []) if isinstance(binary_inventory, Mapping) else []:
        if isinstance(row, Mapping):
            binary_components.append({"name": str(row.get("name") or ""),
                                      "loaded": row.get("loaded") if type(row.get("loaded")) is bool else None,
                                      "sha256": row.get("sha256") if isinstance(row.get("sha256"), str) else None})
    backend = {
        "provider": provider,
        "model_id": str(details.get("model_id") or "") or None,
        "remote": details.get("remote") if type(details.get("remote")) is bool else None,
        "simulated": details.get("simulated") if type(details.get("simulated")) is bool else None,
        "server": ({"implementation": "llama.cpp", "executable_name": executable_name,
                    "executable_sha256": executable_sha,
                    "build_id": runtime_attestation.get("server_build_id"),
                    "model_sha256": runtime_attestation.get("model_sha256"),
                    "projector_sha256": runtime_attestation.get("projector_sha256"),
                    "binary_components": binary_components}
                   if provider == "llama.cpp-local" else None),
    }
    alias = profile.get("alias") or details.get("alias")
    requested = {
        "alias": str(alias) if alias is not None else None,
        "port": profile.get("port") if type(profile.get("port")) is int else None,
        "context_size": profile.get("context_size") if type(profile.get("context_size")) is int else None,
        "parallel": profile.get("parallel") if type(profile.get("parallel")) is int else None,
        "gpu_layers": profile.get("gpu_layers_requested") if type(profile.get("gpu_layers_requested")) is int else None,
        "mmproj_offload": profile.get("mmproj_offload_requested") if type(profile.get("mmproj_offload_requested")) is bool else None,
    }
    evidence = dict(cuda_runtime_evidence or {})
    passed = evidence.get("required") is True and evidence.get("status") == "passed"
    cuda_line = evidence.get("cuda_source_log_line")
    layer_line = evidence.get("model_layer_source_log_line")
    projector_source = evidence.get("projector_evidence_source")
    cuda_confirmed = (passed and evidence.get("cuda_initialization_log_evidence") is True
                      and isinstance(cuda_line, str) and bool(cuda_line.strip())
                      and type(evidence.get("cuda_device_count")) is int and evidence["cuda_device_count"] > 0
                      and type(evidence.get("cuda_reported_total_vram_mib")) is int
                      and evidence["cuda_reported_total_vram_mib"] > 0)
    layers = evidence.get("actual_gpu_layers_offloaded")
    total_layers = evidence.get("total_model_layers")
    layer_confirmed = (passed and type(layers) is int and type(total_layers) is int
                       and total_layers > 0 and 0 < layers <= total_layers
                       and isinstance(layer_line, str) and bool(layer_line.strip()))
    projector_confirmed = (passed and evidence.get("projector_gpu_placement_log_evidence") is True
                           and isinstance(projector_source, str) and bool(projector_source.strip()))
    if passed:
        binding = runtime_attestation
        snapshots = binding.get("startup_log_snapshots") if isinstance(binding, Mapping) else None
        bound_logs = [((snapshots or {}).get(name) or {}).get("sha256") for name in ("stdout", "stderr")]
        bound_pid = binding.get("server_pid") if isinstance(binding, Mapping) else None
        bound_create_time = binding.get("process_create_time_epoch") if isinstance(binding, Mapping) else None
        bound_build = binding.get("server_build_id") if isinstance(binding, Mapping) else None
        valid_bound_logs = all(isinstance(value, str) and len(value) == 64
                               and all(char in "0123456789abcdef" for char in value)
                               for value in bound_logs)
        if (not type(bound_pid) is int or bound_pid <= 0
                or type(bound_create_time) not in (int, float) or bound_create_time <= 0
                or not isinstance(bound_build, str) or not bound_build or not valid_bound_logs):
            raise ValueError("passed CUDA attestation lacks current process, build, or startup-log hash binding")
    if passed and not (cuda_confirmed and layer_confirmed and projector_confirmed):
        raise ValueError("passed CUDA attestation is missing explicit source-bound backend, layer, or projector evidence")
    attestation = {
        "source_status": str(evidence.get("status") or "not_attested"),
        "cuda_backend": {"status": "confirmed" if cuda_confirmed else "not_attested",
                         "device_count": evidence.get("cuda_device_count") if type(evidence.get("cuda_device_count")) is int else None,
                         "reported_total_vram_mib": evidence.get("cuda_reported_total_vram_mib") if type(evidence.get("cuda_reported_total_vram_mib")) is int else None,
                         "source_log_line_sha256": hashlib.sha256(evidence["cuda_source_log_line"].encode("utf-8")).hexdigest() if isinstance(evidence.get("cuda_source_log_line"), str) else None},
        "model_layer_placement": {"status": "confirmed" if layer_confirmed else "not_attested",
                                   "actual_layers": layers if layer_confirmed else None,
                                   "total_layers": total_layers if layer_confirmed else None,
                                   "source_log_line_sha256": hashlib.sha256(evidence["model_layer_source_log_line"].encode("utf-8")).hexdigest() if isinstance(evidence.get("model_layer_source_log_line"), str) else None},
        "projector_placement": {"status": "confirmed" if projector_confirmed else "not_attested",
                                "source": evidence.get("projector_evidence_source") if isinstance(evidence.get("projector_evidence_source"), str) else None},
        "process_binding": {"pid": runtime_attestation.get("server_pid") if type(runtime_attestation.get("server_pid")) is int else None,
                            "process_create_time_epoch": runtime_attestation.get("process_create_time_epoch") if type(runtime_attestation.get("process_create_time_epoch")) in (int, float) else None,
                            "build_id": runtime_attestation.get("server_build_id") if isinstance(runtime_attestation.get("server_build_id"), str) else None,
                            "stdout_log_sha256": ((runtime_attestation.get("startup_log_snapshots") or {}).get("stdout") or {}).get("sha256"),
                            "stderr_log_sha256": ((runtime_attestation.get("startup_log_snapshots") or {}).get("stderr") or {}).get("sha256")},
    }
    snapshot = dict(resource_snapshot or {})
    allowed_resource = ("gpu_available", "gpu_model", "gpu_name", "gpu_vram_total_gib",
                        "gpu_vram_free_gib", "host_ram_total_gib", "host_ram_available_gib",
                        "cpu_count", "cuda_available")
    resources = {key: snapshot[key] for key in allowed_resource if key in snapshot}
    gpu = dict(gpu_identity or {"status": "unavailable", "devices": []})
    return {"schema": SCHEMA, "software": collect_software_snapshot(), "backend": backend,
            "requested_gpu_offload": requested, "gpu_runtime_attestation": attestation,
            "gpu_identity_when_available": gpu, "resource_snapshot_at_run_start": resources}


def validate_runtime_provenance(value: Mapping[str, Any], *, current_software: Mapping[str, Any] | None = None) -> list[str]:
    """Validate required runtime identity and evidence separation without a live model probe."""
    issues = []
    def exact_keys(node: Any, expected: set[str], label: str) -> bool:
        if not isinstance(node, Mapping):
            issues.append(f"runtime provenance {label} must be an object")
            return False
        missing, extra = expected - set(node), set(node) - expected
        if missing: issues.append(f"runtime provenance {label} missing fields: {sorted(missing)}")
        if extra: issues.append(f"runtime provenance {label} contains unsupported fields: {sorted(extra)}")
        return not missing and not extra
    if not exact_keys(value, {"schema","software","backend","requested_gpu_offload","gpu_runtime_attestation",
                              "gpu_identity_when_available","resource_snapshot_at_run_start"}, "root"):
        return issues
    schema = value.get("schema")
    if schema not in {SCHEMA, SCHEMA_V1}:
        issues.append("run manifest lacks supported runtime provenance schema")
    software = value.get("software")
    if exact_keys(software, {"python","os","packages","cuda_runtime"}, "software"):
        exact_keys(software.get("python"), {"version","implementation"}, "software.python")
        exact_keys(software.get("os"), {"system","release","machine"}, "software.os")
        exact_keys(software.get("packages"), set(DISTRIBUTIONS), "software.packages")
        exact_keys(software.get("cuda_runtime"), {"pytorch_compiled_cuda_version"}, "software.cuda_runtime")
        if current_software is not None and dict(software) != dict(current_software):
            issues.append("runtime software versions/platform differ from current environment")
    backend = value.get("backend")
    if exact_keys(backend, {"provider","model_id","remote","simulated","server"}, "backend"):
        server = backend.get("server")
        server_fields = ({"implementation","executable_name","executable_sha256"} if schema == SCHEMA_V1 else
                         {"implementation","executable_name","executable_sha256","build_id","model_sha256","projector_sha256","binary_components"})
        if server is not None and exact_keys(server, server_fields, "backend.server"):
            name = server.get("executable_name")
            digest = server.get("executable_sha256")
            if name is not None and (not isinstance(name,str) or Path(name).name!=name or "/" in name or "\\" in name):
                issues.append("runtime server identity must contain only an executable basename")
            if digest is not None and (not isinstance(digest,str) or len(digest)!=64 or any(c not in "0123456789abcdef" for c in digest)):
                issues.append("runtime server executable digest is malformed")
            if schema != SCHEMA_V1:
                for field in ("model_sha256", "projector_sha256"):
                    item = server.get(field)
                    if item is not None and (not isinstance(item, str) or len(item) != 64 or any(c not in "0123456789abcdef" for c in item)):
                        issues.append(f"runtime server {field} is malformed")
                if server.get("build_id") is not None and (not isinstance(server["build_id"], str) or not server["build_id"]):
                    issues.append("runtime server build identity is malformed")
                components = server.get("binary_components")
                if not isinstance(components, list):
                    issues.append("runtime server binary component identities must be a list")
                else:
                    seen_components = set()
                    for index, component in enumerate(components):
                        if exact_keys(component, {"name", "loaded", "sha256"}, f"runtime server binary component {index}"):
                            component_name = component.get("name")
                            if (not isinstance(component_name, str) or Path(component_name).name != component_name
                                    or "/" in component_name or "\\" in component_name or component_name.casefold() in seen_components):
                                issues.append("runtime server binary component names must be unique basenames")
                            else:
                                seen_components.add(component_name.casefold())
                            if component.get("loaded") is not None and type(component.get("loaded")) is not bool:
                                issues.append("runtime server binary component loaded flag must be boolean or null")
                            component_sha = component.get("sha256")
                            if component_sha is not None and (not isinstance(component_sha, str) or len(component_sha) != 64
                                    or any(c not in "0123456789abcdef" for c in component_sha)):
                                issues.append("runtime server binary component digest is malformed")
    requested = value.get("requested_gpu_offload")
    if exact_keys(requested, {"alias","port","context_size","parallel","gpu_layers","mmproj_offload"}, "requested_gpu_offload"):
        for key in ("port","context_size","parallel","gpu_layers"):
            if requested.get(key) is not None and type(requested.get(key)) is not int:
                issues.append(f"runtime requested setting {key} must be an integer or null")
        if requested.get("mmproj_offload") is not None and type(requested.get("mmproj_offload")) is not bool:
            issues.append("runtime requested projector-offload setting must be a boolean or null")
    attestation = value.get("gpu_runtime_attestation")
    attestation_fields = ({"source_status","cuda_backend","model_layer_placement","projector_placement"} if schema == SCHEMA_V1 else
                          {"source_status","cuda_backend","model_layer_placement","projector_placement","process_binding"})
    if not exact_keys(attestation, attestation_fields, "gpu_runtime_attestation"):
        return issues
    components = ("cuda_backend", "model_layer_placement", "projector_placement")
    cuda_fields = {"status"} if schema == SCHEMA_V1 else {"status","device_count","reported_total_vram_mib","source_log_line_sha256"}
    layer_fields = {"status","actual_layers","total_layers"} if schema == SCHEMA_V1 else {"status","actual_layers","total_layers","source_log_line_sha256"}
    projector_fields = {"status"} if schema == SCHEMA_V1 else {"status","source"}
    exact_keys(attestation.get("cuda_backend"), cuda_fields, "gpu_runtime_attestation.cuda_backend")
    exact_keys(attestation.get("model_layer_placement"), layer_fields, "gpu_runtime_attestation.model_layer_placement")
    exact_keys(attestation.get("projector_placement"), projector_fields, "gpu_runtime_attestation.projector_placement")
    if schema != SCHEMA_V1:
        binding = attestation.get("process_binding")
        if exact_keys(binding, {"pid","process_create_time_epoch","build_id","stdout_log_sha256","stderr_log_sha256"}, "gpu_runtime_attestation.process_binding"):
            if binding.get("pid") is not None and (type(binding["pid"]) is not int or binding["pid"] <= 0):
                issues.append("runtime process binding PID is invalid")
            if binding.get("process_create_time_epoch") is not None and (type(binding["process_create_time_epoch"]) not in (int,float) or binding["process_create_time_epoch"] <= 0):
                issues.append("runtime process binding creation time is invalid")
            for field in ("stdout_log_sha256","stderr_log_sha256"):
                value_sha = binding.get(field)
                if value_sha is not None and (not isinstance(value_sha, str) or len(value_sha) != 64 or any(c not in "0123456789abcdef" for c in value_sha)):
                    issues.append(f"runtime process binding {field} is malformed")
        cuda = attestation.get("cuda_backend") or {}
        for field in ("device_count","reported_total_vram_mib"):
            item = cuda.get(field)
            if item is not None and (type(item) is not int or item < 0):
                issues.append(f"runtime CUDA evidence {field} must be a nonnegative integer or null")
        for node_name, field in (("cuda_backend","source_log_line_sha256"), ("model_layer_placement","source_log_line_sha256")):
            item = (attestation.get(node_name) or {}).get(field)
            if item is not None and (not isinstance(item, str) or len(item) != 64 or any(c not in "0123456789abcdef" for c in item)):
                issues.append(f"runtime {node_name} source-log fingerprint is malformed")
    statuses = [((attestation.get(name) or {}).get("status")) for name in components]
    if any(status not in {"confirmed", "not_attested"} for status in statuses):
        issues.append("runtime GPU evidence has an invalid confirmation status")
    source_status=attestation.get("source_status")
    if source_status not in {"passed","not_required","not_attested"}:
        issues.append("runtime GPU evidence has an invalid source status")
    if source_status == "passed":
        if statuses != ["confirmed", "confirmed", "confirmed"]:
            issues.append("passed CUDA runtime evidence is not fully attested")
        layers = (attestation.get("model_layer_placement") or {})
        actual, total = layers.get("actual_layers"), layers.get("total_layers")
        if type(actual) is not int or type(total) is not int or total <= 0 or not (0 <= actual <= total):
            issues.append("passed CUDA runtime evidence lacks valid actual layer placement counts")
        if schema != SCHEMA_V1:
            cuda = attestation.get("cuda_backend") or {}
            layer = attestation.get("model_layer_placement") or {}
            projector = attestation.get("projector_placement") or {}
            binding = attestation.get("process_binding") or {}
            for label, value in (("CUDA source-line hash", cuda.get("source_log_line_sha256")),
                                 ("model-layer source-line hash", layer.get("source_log_line_sha256"))):
                if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    issues.append(f"passed CUDA runtime evidence lacks a valid {label}")
            if type(cuda.get("device_count")) is not int or cuda["device_count"] < 1:
                issues.append("passed CUDA runtime evidence lacks positive device discovery")
            if type(cuda.get("reported_total_vram_mib")) is not int or cuda["reported_total_vram_mib"] < 1:
                issues.append("passed CUDA runtime evidence lacks a positive backend-reported VRAM value")
            if type(layer.get("actual_layers")) is not int or layer["actual_layers"] < 1:
                issues.append("passed CUDA runtime evidence lacks positive actual model-layer placement")
            if not isinstance(projector.get("source"), str) or not projector["source"].strip():
                issues.append("passed CUDA runtime evidence lacks a projector placement evidence source")
            if (type(binding.get("pid")) is not int or binding["pid"] <= 0
                    or type(binding.get("process_create_time_epoch")) not in (int, float)
                    or binding["process_create_time_epoch"] <= 0
                    or not isinstance(binding.get("build_id"), str) or not binding["build_id"]):
                issues.append("passed CUDA runtime evidence lacks live process/build binding")
            for field in ("stdout_log_sha256", "stderr_log_sha256"):
                value = binding.get(field)
                if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
                    issues.append(f"passed CUDA runtime evidence lacks {field}")
    elif any(status == "confirmed" for status in statuses):
        issues.append("requested GPU settings cannot be represented as confirmed actual placement")
    gpu = value.get("gpu_identity_when_available")
    if exact_keys(gpu, {"status","devices"}, "gpu_identity_when_available"):
        if gpu.get("status") not in {"available","unavailable"} or not isinstance(gpu.get("devices"),list):
            issues.append("runtime GPU identity status or devices are malformed")
        for index, device in enumerate(gpu.get("devices", [])):
            exact_keys(device, {"name","driver_version","compute_capability"}, f"gpu device {index}")
        if gpu.get("status")=="available" and not gpu.get("devices"):
            issues.append("available runtime GPU identity must include a device")
        if gpu.get("status")=="unavailable" and gpu.get("devices"):
            issues.append("unavailable runtime GPU identity cannot include devices")
    resources=value.get("resource_snapshot_at_run_start")
    allowed_resources={"gpu_available","gpu_model","gpu_name","gpu_vram_total_gib","gpu_vram_free_gib",
                       "host_ram_total_gib","host_ram_available_gib","cpu_count","cuda_available"}
    if not isinstance(resources,Mapping) or set(resources)-allowed_resources:
        issues.append("runtime resource snapshot contains unsupported or malformed fields")
    # This schema deliberately stores names/hashes, never absolute machine paths.
    forbidden_keys = {"path", "executable_path", "model_path", "projector_path", "attestation_path", "stdout_log", "stderr_log"}
    def scan(node: Any, where: str = "runtime provenance") -> None:
        if isinstance(node, Mapping):
            for key, child in node.items():
                if str(key).casefold() in forbidden_keys:
                    issues.append(f"{where} contains a forbidden local path field")
                scan(child, where)
        elif isinstance(node, list):
            for child in node:
                scan(child, where)
    scan(value)
    return issues


def runtime_identity_for_hash(value: Mapping[str, Any]) -> dict[str, Any]:
    """Return stable runtime identity; transient free-memory samples stay recorded but unhashed."""
    identity = dict(value)
    identity.pop("resource_snapshot_at_run_start", None)
    return identity
