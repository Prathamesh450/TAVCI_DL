"""Strict, build-scoped parsing of llama.cpp startup placement evidence.

Only message formats present in the reviewed local b12387-a956a852c package are
parsed here. Projector placement has no verified positive signature for that build
and therefore intentionally remains unavailable/fail-closed.
"""
from __future__ import annotations

import re
from typing import Any

from .llama_runtime_attestation import LLAMA_CPP_BUILD_ID

# No authoritative projector-placement event/API is verified for this build.
PROJECTOR_GPU_ATTESTATION_SUPPORTED = False
PROJECTOR_GPU_ATTESTATION_BLOCK_REASON = (
    "no verified projector GPU-placement evidence profile exists for "
    f"llama.cpp build {LLAMA_CPP_BUILD_ID}"
)

_CUDA_DEVICE_RECORD = re.compile(
    r"\bggml_cuda_init:\s*found\s+(\d+)\s+CUDA devices\s+"
    r"\(Total VRAM:\s*(\d+)\s+MiB\)\s*:?[ \t]*$", re.I)
_CUDA_FAILURE = re.compile(
    r"(?:failed|error|unable)\s+to\s+(?:initialize|initialise|init).*CUDA|"
    r"CUDA.*(?:initialization|initialisation|init).*(?:failed|error)|"
    r"no CUDA devices", re.I)
_LAYER_RECORD = re.compile(r"\boffloaded\s+(\d+)\s*/\s*(\d+)\s+layers\s+to\s+GPU\b", re.I)


def parse_cuda_device_initialization(log_text: str, build_id: str) -> dict[str, Any]:
    """Require one non-zero ggml_cuda_init device-discovery record from this build."""
    if build_id != LLAMA_CPP_BUILD_ID:
        raise ValueError(f"no verified CUDA startup-log profile for llama.cpp build {build_id!r}")
    if not isinstance(log_text, str) or not log_text:
        raise ValueError("CUDA startup log is missing or empty")
    lines = log_text.splitlines()
    if any(_CUDA_FAILURE.search(line) for line in lines):
        raise ValueError("CUDA startup log contains a failure or contradictory initialization record")
    matches = [(line, _CUDA_DEVICE_RECORD.search(line)) for line in lines]
    matches = [(line, match) for line, match in matches if match]
    if len(matches) != 1:
        raise ValueError("startup log must contain exactly one build-verified ggml_cuda_init device record")
    line, match = matches[0]
    device_count, total_vram_mib = (int(match.group(1)), int(match.group(2)))
    if device_count < 1 or total_vram_mib < 1:
        raise ValueError("ggml_cuda_init record reports zero CUDA devices or zero total VRAM")
    return {"evidence": "ggml_cuda_init_device_discovery", "build_id": build_id,
            "device_count": device_count, "reported_total_vram_mib": total_vram_mib,
            "source_log_line": line}


def parse_model_layer_offload(model_section: str, build_id: str) -> dict[str, Any]:
    """Require one explicit actual layer-count line inside the bound model section."""
    if build_id != LLAMA_CPP_BUILD_ID:
        raise ValueError(f"no verified layer-offload log profile for llama.cpp build {build_id!r}")
    if not isinstance(model_section, str) or not model_section:
        raise ValueError("bound model-load section is missing")
    matches = [(line, _LAYER_RECORD.search(line)) for line in model_section.splitlines()]
    matches = [(line, match) for line, match in matches if match]
    if len(matches) != 1:
        raise ValueError("model-load section must contain exactly one explicit actual layer-offload record")
    line, match = matches[0]
    actual, total = int(match.group(1)), int(match.group(2))
    if total <= 0 or actual < 0 or actual > total:
        raise ValueError("model-layer offload counts are invalid")
    return {"actual_gpu_layers_offloaded": actual, "total_model_layers": total,
            "source_log_line": line, "build_id": build_id}


def reject_unverified_projector_log_placement(projector_section: str, expected_projector_path: str,
                                             build_id: str) -> None:
    """Reject all text-only projector placements until exact-build semantics are verified.

    The installed build's available artifact strings and startup log confirm the
    projector load and the request flag, but do not establish GPU allocation. No
    success phrase is registered for this build, so even persuasive prose cannot
    pass this function.
    """
    if build_id != LLAMA_CPP_BUILD_ID:
        raise ValueError(f"projector placement evidence profile is unreviewed for build {build_id!r}")
    if not expected_projector_path or not isinstance(projector_section, str) or expected_projector_path.casefold() not in projector_section.casefold():
        raise ValueError("projector startup section is not bound to the configured projector path")
    if not PROJECTOR_GPU_ATTESTATION_SUPPORTED:
        raise ValueError(f"{PROJECTOR_GPU_ATTESTATION_BLOCK_REASON}; projector placement remains unverified")
    raise ValueError("a projector evidence parser has not been registered for this build")

