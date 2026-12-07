"""Hardware inspection, NVIDIA CUDA verification, and automatic device selection."""

from __future__ import annotations

import contextlib
import ctypes
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from typing import Any, Literal

from pydantic import BaseModel, Field


class GPUInfo(BaseModel):
    """Hardware telemetry for a single detected NVIDIA GPU."""

    index: int
    name: str
    compute_capability: str | None = None
    total_memory_mb: int
    free_memory_mb: int
    used_memory_mb: int
    utilization_percent: int | None = None
    driver_version: str | None = None
    cuda_version: str | None = None


class AMPConfig(BaseModel):
    """Automatic mixed-precision configuration tailored to the active device."""

    enabled: bool
    dtype_name: Literal["float16", "bfloat16", "float32"]
    use_grad_scaler: bool
    reason: str


class HardwareReport(BaseModel):
    """Complete platform hardware and ML acceleration compatibility report."""

    os_name: str
    os_version: str
    architecture: str
    python_version: str
    cpu_count_logical: int
    ram_total_gb: float | None = None
    ram_available_gb: float | None = None
    nvidia_driver_detected: bool
    gpus: list[GPUInfo] = Field(default_factory=list)
    torch_installed: bool
    torch_version: str | None = None
    torch_cuda_available: bool = False
    torch_cuda_version: str | None = None
    torch_cuda_usable: bool = False
    torch_cuda_error: str | None = None
    amp_config: AMPConfig
    xgboost_installed: bool = False
    xgboost_version: str | None = None
    xgboost_cuda_supported: bool = False
    cudf_available: bool = False
    cudf_reason: str = ""
    selected_device: Literal["cuda", "cpu"] = "cpu"
    fallback_reason: str | None = None


def _get_memory_gb() -> tuple[float | None, float | None]:
    """Query total and available physical RAM in GB without extra third-party dependencies."""
    system = platform.system()
    if system == "Windows":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return (
                    round(stat.ullTotalPhys / (1024**3), 2),
                    round(stat.ullAvailPhys / (1024**3), 2),
                )
        except Exception:
            return None, None
    elif system == "Linux":
        try:
            meminfo: dict[str, int] = {}
            with open("/proc/meminfo", encoding="utf-8") as fh:
                for line in fh:
                    parts = line.split(":")
                    if len(parts) == 2:
                        meminfo[parts[0].strip()] = int(parts[1].strip().split()[0])
            total = meminfo.get("MemTotal")
            avail = meminfo.get("MemAvailable")
            return (
                round(total / (1024**2), 2) if total else None,
                round(avail / (1024**2), 2) if avail else None,
            )
        except Exception:
            return None, None
    return None, None


def _query_gpus_via_nvml() -> tuple[bool, list[GPUInfo]]:
    """Query NVIDIA GPUs via NVML (nvidia-ml-py)."""
    try:
        import pynvml
    except Exception:
        return False, []

    try:
        pynvml.nvmlInit()
    except Exception:
        return False, []

    gpus: list[GPUInfo] = []
    try:
        driver_ver = pynvml.nvmlSystemGetDriverVersion()
        if isinstance(driver_ver, bytes):
            driver_ver = driver_ver.decode("utf-8", errors="ignore")

        cuda_driver_ver: str | None = None
        try:
            raw_cuda = pynvml.nvmlSystemGetCudaDriverVersion_v2()
            cuda_driver_ver = f"{raw_cuda // 1000}.{(raw_cuda % 1000) // 10}"
        except Exception:
            cuda_driver_ver = None

        device_count = pynvml.nvmlDeviceGetCount()
        for idx in range(device_count):
            handle = pynvml.nvmlDeviceGetHandleByIndex(idx)
            name = pynvml.nvmlDeviceGetName(handle)
            if isinstance(name, bytes):
                name = name.decode("utf-8", errors="ignore")
            mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
            try:
                major, minor = pynvml.nvmlDeviceGetCudaComputeCapability(handle)
                cc = f"{major}.{minor}"
            except Exception:
                cc = None
            try:
                util = int(pynvml.nvmlDeviceGetUtilizationRates(handle).gpu)
            except Exception:
                util = None
            gpus.append(
                GPUInfo(
                    index=idx,
                    name=str(name),
                    compute_capability=cc,
                    total_memory_mb=int(mem.total // (1024**2)),
                    free_memory_mb=int(mem.free // (1024**2)),
                    used_memory_mb=int(mem.used // (1024**2)),
                    utilization_percent=util,
                    driver_version=str(driver_ver),
                    cuda_version=cuda_driver_ver,
                )
            )
        return True, gpus
    except Exception:
        return False, []
    finally:
        with contextlib.suppress(Exception):
            pynvml.nvmlShutdown()


def _query_gpus_via_nvidia_smi() -> tuple[bool, list[GPUInfo]]:
    """Fallback NVIDIA GPU query using nvidia-smi CLI."""
    if not shutil.which("nvidia-smi"):
        return False, []
    try:
        cmd = [
            "nvidia-smi",
            "--query-gpu=index,name,driver_version,memory.total,memory.free,memory.used,compute_cap,utilization.gpu",
            "--format=csv,noheader,nounits",
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=10, check=True)
        gpus: list[GPUInfo] = []
        for line in result.stdout.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 8:
                gpus.append(
                    GPUInfo(
                        index=int(parts[0]),
                        name=parts[1],
                        driver_version=parts[2],
                        total_memory_mb=int(float(parts[3])),
                        free_memory_mb=int(float(parts[4])),
                        used_memory_mb=int(float(parts[5])),
                        compute_capability=parts[6] if parts[6] != "[N/A]" else None,
                        utilization_percent=(
                            int(float(parts[7])) if parts[7] not in {"[N/A]", "N/A"} else None
                        ),
                    )
                )
        return True, gpus
    except Exception:
        return False, []


def _probe_pytorch_cuda() -> dict[str, Any]:
    """Verify PyTorch installation AND actually execute a tiny CUDA tensor operation."""
    info: dict[str, Any] = {
        "installed": False,
        "version": None,
        "cuda_available": False,
        "cuda_version": None,
        "cuda_usable": False,
        "cuda_error": None,
        "compute_capability": None,
    }
    try:
        import torch
    except Exception as exc:
        info["cuda_error"] = f"PyTorch not importable: {exc}"
        return info

    info["installed"] = True
    info["version"] = str(torch.__version__)
    info["cuda_version"] = torch.version.cuda
    info["cuda_available"] = bool(torch.cuda.is_available())

    if not info["cuda_available"]:
        if info["cuda_version"] is None:
            info["cuda_error"] = "CPU-only PyTorch wheel installed (torch.version.cuda is None)."
        else:
            info["cuda_error"] = "torch.cuda.is_available() returned False."
        return info

    try:
        major, minor = torch.cuda.get_device_capability(0)
        info["compute_capability"] = (major, minor)
        # Execute an actual GPU kernel to confirm compute capability compatibility
        x = torch.ones((16, 16), device="cuda", dtype=torch.float32)
        y = torch.matmul(x, x)
        _ = float(y[0, 0].item())
        torch.cuda.synchronize()
        info["cuda_usable"] = True
    except Exception as exc:
        info["cuda_usable"] = False
        info["cuda_error"] = f"PyTorch CUDA kernel verification failed: {exc}"
    return info


def _probe_xgboost_cuda(has_nvidia_gpu: bool) -> tuple[bool, str | None, bool]:
    """Check whether XGBoost is installed and supports CUDA hist training."""
    try:
        import numpy as np
        import xgboost as xgb
    except Exception:
        return False, None, False

    version = str(xgb.__version__)
    if not has_nvidia_gpu:
        return True, version, False

    try:
        x_sample = np.array([[0.0, 1.0], [1.0, 0.0], [0.2, 0.8], [0.9, 0.1]], dtype=np.float32)
        y_sample = np.array([0, 1, 0, 1], dtype=np.float32)
        dmat = xgb.DMatrix(x_sample, label=y_sample)
        xgb.train(
            {"tree_method": "hist", "device": "cuda", "max_depth": 1, "verbosity": 0},
            dmat,
            num_boost_round=1,
        )
        return True, version, True
    except Exception:
        return True, version, False


def _probe_cudf() -> tuple[bool, str]:
    """Check RAPIDS cuDF availability and document platform constraints transparently."""
    if platform.system() == "Windows":
        return (
            False,
            "RAPIDS cuDF does not publish native Windows wheels; using multi-threaded Polars + PyArrow on Windows (cuDF activates automatically on compatible Linux/WSL2/Docker GPU environments).",
        )
    if importlib.util.find_spec("cudf") is None:
        return (
            False,
            "RAPIDS cuDF is not installed in this environment; using Polars + PyArrow.",
        )
    try:
        import cudf  # noqa: F401

        return True, "RAPIDS cuDF is available and ready for GPU DataFrame acceleration."
    except Exception as exc:
        return False, f"RAPIDS cuDF import failed ({exc}); falling back to Polars + PyArrow."


def resolve_amp_config(
    device: Literal["cuda", "cpu"],
    compute_capability: tuple[int, int] | None = None,
    requested_amp: bool = True,
) -> AMPConfig:
    """Select the safest mixed-precision dtype for the detected GPU architecture."""
    if device != "cuda" or not requested_amp:
        return AMPConfig(
            enabled=False,
            dtype_name="float32",
            use_grad_scaler=False,
            reason="AMP disabled (running on CPU or disabled in config).",
        )
    if compute_capability is not None and compute_capability >= (8, 0):
        return AMPConfig(
            enabled=True,
            dtype_name="bfloat16",
            use_grad_scaler=False,
            reason=f"Ampere+ GPU (CC {compute_capability[0]}.{compute_capability[1]}) supports native bfloat16 AMP.",
        )
    if compute_capability is not None and compute_capability >= (7, 0):
        return AMPConfig(
            enabled=True,
            dtype_name="float16",
            use_grad_scaler=True,
            reason=f"Volta/Turing GPU (CC {compute_capability[0]}.{compute_capability[1]}) supports FP16 AMP with GradScaler.",
        )
    return AMPConfig(
        enabled=False,
        dtype_name="float32",
        use_grad_scaler=False,
        reason="GPU compute capability < 7.0 or unknown; using FP32 for numerical stability.",
    )


def detect_hardware(
    requested_device: Literal["auto", "cuda", "cpu"] = "auto",
    min_free_vram_mb: int = 1024,
    requested_amp: bool = True,
) -> HardwareReport:
    """Inspect OS, CPU, RAM, NVIDIA GPU, PyTorch CUDA, XGBoost CUDA, and RAPIDS cuDF."""
    ram_total, ram_avail = _get_memory_gb()
    driver_detected, gpus = _query_gpus_via_nvml()
    if not driver_detected:
        driver_detected, gpus = _query_gpus_via_nvidia_smi()

    torch_info = _probe_pytorch_cuda()
    xgb_installed, xgb_ver, xgb_cuda = _probe_xgboost_cuda(has_nvidia_gpu=bool(gpus))
    cudf_avail, cudf_reason = _probe_cudf()

    selected_device: Literal["cuda", "cpu"] = "cpu"
    fallback_reason: str | None = None

    if requested_device == "cpu":
        selected_device = "cpu"
        fallback_reason = "CPU explicitly requested via configuration."
    else:
        if not gpus:
            fallback_reason = "No NVIDIA GPU detected; falling back to CPU."
        elif not torch_info["cuda_usable"]:
            fallback_reason = (
                torch_info["cuda_error"]
                or "PyTorch CUDA is unavailable or incompatible; falling back to CPU."
            )
        elif gpus[0].free_memory_mb < min_free_vram_mb:
            fallback_reason = (
                f"Free GPU VRAM ({gpus[0].free_memory_mb} MiB) is below configured threshold "
                f"({min_free_vram_mb} MiB); falling back to CPU."
            )
        else:
            selected_device = "cuda"

    amp_cfg = resolve_amp_config(
        device=selected_device,
        compute_capability=torch_info["compute_capability"],
        requested_amp=requested_amp,
    )

    return HardwareReport(
        os_name=platform.system(),
        os_version=platform.version(),
        architecture=platform.machine(),
        python_version=f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        cpu_count_logical=os.cpu_count() or 1,
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        nvidia_driver_detected=driver_detected,
        gpus=gpus,
        torch_installed=torch_info["installed"],
        torch_version=torch_info["version"],
        torch_cuda_available=torch_info["cuda_available"],
        torch_cuda_version=torch_info["cuda_version"],
        torch_cuda_usable=torch_info["cuda_usable"],
        torch_cuda_error=torch_info["cuda_error"],
        amp_config=amp_cfg,
        xgboost_installed=xgb_installed,
        xgboost_version=xgb_ver,
        xgboost_cuda_supported=xgb_cuda,
        cudf_available=cudf_avail,
        cudf_reason=cudf_reason,
        selected_device=selected_device,
        fallback_reason=fallback_reason,
    )


def select_device(
    requested_device: Literal["auto", "cuda", "cpu"] = "auto",
    model_name: str | None = None,
    gpu_enabled_models: list[str] | None = None,
    min_free_vram_mb: int = 1024,
) -> Literal["cuda", "cpu"]:
    """Select the optimal compute device, keeping CPU-optimal models on CPU."""
    if requested_device == "cpu":
        return "cpu"

    if (
        model_name is not None
        and gpu_enabled_models is not None
        and model_name not in gpu_enabled_models
    ):
        return "cpu"

    report = detect_hardware(requested_device=requested_device, min_free_vram_mb=min_free_vram_mb)
    if model_name == "xgboost":
        return "cuda" if (report.xgboost_cuda_supported and report.gpus) else "cpu"
    return report.selected_device


def get_xgboost_device_params(
    requested_device: Literal["auto", "cuda", "cpu"] = "auto",
    min_free_vram_mb: int = 1024,
) -> dict[str, str]:
    """Return validated XGBoost tree_method and device parameters with automatic CPU fallback."""
    if requested_device == "cpu":
        return {"tree_method": "hist", "device": "cpu"}
    report = detect_hardware(requested_device=requested_device, min_free_vram_mb=min_free_vram_mb)
    if report.xgboost_cuda_supported and report.gpus and report.gpus[0].free_memory_mb >= min_free_vram_mb:
        return {"tree_method": "hist", "device": "cuda"}
    return {"tree_method": "hist", "device": "cpu"}
