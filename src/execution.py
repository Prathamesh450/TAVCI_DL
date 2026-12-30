"""Portable execution-target and host detection; cloud inference is always explicitly selected."""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Mapping, Optional

EXECUTION_TARGETS = ("local", "kaggle_batch")


@dataclass(frozen=True)
class RuntimeEnvironment:
    name: str
    operating_system: str
    has_cuda: Optional[bool]


def detect_runtime_environment(env: Optional[Mapping[str, str]] = None, system_name: Optional[str] = None,
                               cuda_available: Optional[bool] = None) -> RuntimeEnvironment:
    e = os.environ if env is None else env
    system = system_name or platform.system()
    if e.get("KAGGLE_KERNEL_RUN_TYPE") or e.get("KAGGLE_URL_BASE"):
        name = "kaggle"
    elif e.get("LIGHTNING_STUDIO_NAME") or e.get("LIGHTNING_CLUSTER_ID") or e.get("LIGHTNING_APP_STATE"):
        name = "lightning_cpu" if cuda_available is not True else "lightning_gpu"
    elif system == "Windows":
        name = "local_windows"
    else:
        name = "local_unix"
    return RuntimeEnvironment(name=name, operating_system=system, has_cuda=cuda_available)


def selected_execution_target(env: Optional[Mapping[str, str]] = None) -> str:
    e = os.environ if env is None else env
    target = e.get("EAIC_EXECUTION_TARGET", "local").strip().lower()
    if target not in EXECUTION_TARGETS:
        raise ValueError(f"EAIC_EXECUTION_TARGET must be one of {EXECUTION_TARGETS}")
    return target


def require_remote_consent(target: str, confirmed: bool) -> None:
    if target not in EXECUTION_TARGETS:
        raise ValueError(f"unknown execution target {target!r}")
    if target == "kaggle_batch" and not confirmed:
        raise PermissionError("Kaggle batch processing requires a deliberate cloud-upload confirmation")
