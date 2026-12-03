from __future__ import annotations

import os
import subprocess
from functools import lru_cache
from shutil import which


def _env_flag(name: str) -> bool:
    value = os.getenv(name, "").strip().lower()
    return value in {"1", "true", "yes", "on"}


def gpu_allowed() -> bool:
    return not (_env_flag("ENERGY_FORECASTING_FORCE_CPU") or _env_flag("DUBNA_FORCE_CPU"))


@lru_cache(maxsize=1)
def has_nvidia_gpu() -> bool:
    if not gpu_allowed():
        return False
    if which("nvidia-smi") is None:
        return False
    try:
        result = subprocess.run(
            ["nvidia-smi", "-L"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return result.returncode == 0 and "GPU" in result.stdout
    except Exception:
        return False


@lru_cache(maxsize=1)
def detected_gpu_name() -> str | None:
    if not has_nvidia_gpu():
        return None
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        if result.returncode == 0:
            names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
            if names:
                return names[0]
    except Exception:
        return None
    return None


def describe_runtime() -> str:
    if not gpu_allowed():
        return "CPU only (forced by environment)"
    gpu_name = detected_gpu_name()
    if gpu_name:
        return f"GPU enabled ({gpu_name})"
    return "CPU only (no NVIDIA GPU detected)"


def xgboost_training_params(params: dict[str, object]) -> dict[str, object]:
    resolved = dict(params)
    resolved.setdefault("tree_method", "hist")
    resolved.setdefault("device", "cuda" if has_nvidia_gpu() else "cpu")
    return resolved


def catboost_training_params(params: dict[str, object]) -> dict[str, object]:
    resolved = dict(params)
    if has_nvidia_gpu():
        resolved.setdefault("task_type", "GPU")
        resolved.setdefault("devices", "0")
    else:
        resolved.setdefault("task_type", "CPU")
    return resolved


def lightgbm_training_params(params: dict[str, object]) -> dict[str, object]:
    resolved = dict(params)
    if has_nvidia_gpu():
        resolved.setdefault("device_type", "gpu")
        resolved.setdefault("gpu_platform_id", 0)
        resolved.setdefault("gpu_device_id", 0)
        resolved.setdefault("max_bin", 255)
    else:
        resolved.setdefault("device_type", "cpu")
    return resolved


def torch_device_name() -> str:
    if not gpu_allowed():
        return "cpu"
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "cpu"
