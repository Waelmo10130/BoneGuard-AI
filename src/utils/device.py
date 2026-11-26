"""Device detection, memory inspection, and safe batch/AMP helpers."""

from __future__ import annotations

import ctypes
import gc
import logging
import os
import platform
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from typing import Any, ContextManager, Optional, Union

import torch

logger = logging.getLogger("boneguard.device")

_BYTES_PER_GIB = 1024**3


@dataclass(frozen=True)
class DeviceInfo:
    """Structured snapshot of compute and memory resources."""

    device_type: str
    device_name: str
    cuda_available: bool
    mps_available: bool
    device_count: int
    cuda_version: Optional[str]
    total_vram_gb: Optional[float]
    free_vram_gb: Optional[float]
    system_ram_total_gb: float
    system_ram_available_gb: float
    cpu_count: int

    def to_dict(self) -> dict[str, Any]:
        """Serialize device info to a plain dictionary."""
        return asdict(self)


def is_cuda_available() -> bool:
    """Return True if PyTorch CUDA is available and at least one GPU is visible."""
    return bool(torch.cuda.is_available() and torch.cuda.device_count() > 0)


def is_mps_available() -> bool:
    """Return True if Apple MPS backend is available."""
    mps_backend = getattr(torch.backends, "mps", None)
    return bool(mps_backend is not None and mps_backend.is_available())


def get_system_memory_gb() -> tuple[float, float]:
    """Return ``(total_ram_gb, available_ram_gb)`` using OS-native fallbacks."""
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        return round(vm.total / _BYTES_PER_GIB, 2), round(vm.available / _BYTES_PER_GIB, 2)
    except ImportError:
        pass

    system = platform.system()
    if system == "Windows":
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
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        stat = _MemoryStatusEx()
        stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
            return (
                round(stat.ullTotalPhys / _BYTES_PER_GIB, 2),
                round(stat.ullAvailPhys / _BYTES_PER_GIB, 2),
            )
    elif os.path.exists("/proc/meminfo"):
        meminfo: dict[str, int] = {}
        with open("/proc/meminfo", "r", encoding="utf-8") as fh:
            for line in fh:
                parts = line.split(":")
                if len(parts) == 2:
                    key = parts[0].strip()
                    val_kb = parts[1].strip().split()[0]
                    if val_kb.isdigit():
                        meminfo[key] = int(val_kb) * 1024
        total = meminfo.get("MemTotal", 0)
        avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        if total > 0:
            return round(total / _BYTES_PER_GIB, 2), round(avail / _BYTES_PER_GIB, 2)

    return 0.0, 0.0


def get_device(preferred: Optional[str] = None) -> torch.device:
    """Resolve the best available PyTorch device with safe CPU fallback.

    Args:
        preferred: Optional requested device string (e.g. ``"auto"``, ``"cpu"``,
            ``"cuda"``, ``"cuda:0"``, ``"mps"``). Reads ``BONEGUARD_DEVICE`` if
            ``preferred`` is ``None``.
    """
    choice = (preferred or os.getenv("BONEGUARD_DEVICE", "auto")).strip().lower()

    if choice in ("", "auto"):
        if is_cuda_available():
            return torch.device("cuda:0")
        if is_mps_available():
            return torch.device("mps")
        return torch.device("cpu")

    if choice == "cpu":
        return torch.device("cpu")

    if choice.startswith("cuda"):
        if not is_cuda_available():
            logger.warning("Requested device '%s' is unavailable; falling back to CPU.", choice)
            return torch.device("cpu")
        if ":" in choice:
            idx_str = choice.split(":", 1)[1]
            try:
                idx = int(idx_str)
            except ValueError:
                logger.warning("Invalid CUDA index '%s'; falling back to cuda:0.", choice)
                return torch.device("cuda:0")
            if idx < 0 or idx >= torch.cuda.device_count():
                logger.warning(
                    "CUDA index %d out of range (count=%d); falling back to cuda:0.",
                    idx,
                    torch.cuda.device_count(),
                )
                return torch.device("cuda:0")
            return torch.device(f"cuda:{idx}")
        return torch.device("cuda:0")

    if choice == "mps":
        if is_mps_available():
            return torch.device("mps")
        logger.warning("Requested MPS device is unavailable; falling back to CPU.")
        return torch.device("cpu")

    logger.warning("Unrecognized device '%s'; falling back to CPU.", choice)
    return torch.device("cpu")


def _coerce_device(device: Optional[Union[torch.device, str]]) -> torch.device:
    if isinstance(device, torch.device):
        return device
    return get_device(device)


def get_device_memory_info(device: Optional[Union[torch.device, str]] = None) -> dict[str, Any]:
    """Inspect system RAM and, when active, CUDA VRAM statistics in GiB."""
    dev = _coerce_device(device)
    total_ram_gb, avail_ram_gb = get_system_memory_gb()
    info: dict[str, Any] = {
        "device": str(dev),
        "system_ram_total_gb": total_ram_gb,
        "system_ram_available_gb": avail_ram_gb,
    }

    if dev.type == "cuda" and is_cuda_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        props = torch.cuda.get_device_properties(idx)
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        info.update(
            {
                "cuda_device_index": idx,
                "cuda_device_name": props.name,
                "vram_total_gb": round(total_bytes / _BYTES_PER_GIB, 2),
                "vram_free_gb": round(free_bytes / _BYTES_PER_GIB, 2),
                "vram_allocated_gb": round(torch.cuda.memory_allocated(idx) / _BYTES_PER_GIB, 4),
                "vram_reserved_gb": round(torch.cuda.memory_reserved(idx) / _BYTES_PER_GIB, 4),
            }
        )
    return info


def get_device_info(device: Optional[Union[torch.device, str]] = None) -> DeviceInfo:
    """Return a structured ``DeviceInfo`` summary for logging and diagnostics."""
    dev = _coerce_device(device)
    cuda_ok = is_cuda_available()
    mps_ok = is_mps_available()
    total_ram_gb, avail_ram_gb = get_system_memory_gb()

    total_vram_gb: Optional[float] = None
    free_vram_gb: Optional[float] = None
    if dev.type == "cuda" and cuda_ok:
        idx = dev.index if dev.index is not None else 0
        device_name = torch.cuda.get_device_name(idx)
        free_bytes, total_bytes = torch.cuda.mem_get_info(idx)
        total_vram_gb = round(total_bytes / _BYTES_PER_GIB, 2)
        free_vram_gb = round(free_bytes / _BYTES_PER_GIB, 2)
    elif dev.type == "mps":
        device_name = "Apple MPS"
    else:
        device_name = platform.processor() or platform.machine() or "CPU"

    return DeviceInfo(
        device_type=dev.type,
        device_name=device_name,
        cuda_available=cuda_ok,
        mps_available=mps_ok,
        device_count=torch.cuda.device_count() if cuda_ok else 0,
        cuda_version=torch.version.cuda if cuda_ok else None,
        total_vram_gb=total_vram_gb,
        free_vram_gb=free_vram_gb,
        system_ram_total_gb=total_ram_gb,
        system_ram_available_gb=avail_ram_gb,
        cpu_count=os.cpu_count() or 1,
    )


def clear_device_cache(device: Optional[Union[torch.device, str]] = None) -> None:
    """Trigger garbage collection and release cached CUDA memory if applicable."""
    gc.collect()
    dev = _coerce_device(device)
    if dev.type == "cuda" and is_cuda_available():
        torch.cuda.empty_cache()


def is_amp_supported(device: Optional[Union[torch.device, str]] = None) -> bool:
    """Return True if float16 AMP with GradScaler is recommended for the device."""
    dev = _coerce_device(device)
    return dev.type == "cuda" and is_cuda_available()


def amp_autocast(
    device: Optional[Union[torch.device, str]] = None,
    enabled: Optional[bool] = None,
    dtype: Optional[torch.dtype] = None,
) -> ContextManager[Any]:
    """Return a safe autocast context manager (no-op on CPU unless explicitly enabled)."""
    dev = _coerce_device(device)
    use_amp = is_amp_supported(dev) if enabled is None else enabled
    if not use_amp:
        return nullcontext()

    target_dtype = dtype or (torch.float16 if dev.type == "cuda" else torch.bfloat16)
    return torch.amp.autocast(device_type=dev.type, dtype=target_dtype, enabled=True)


def create_grad_scaler(
    device: Optional[Union[torch.device, str]] = None,
    enabled: Optional[bool] = None,
) -> torch.amp.GradScaler:
    """Create a ``torch.amp.GradScaler`` safely enabled only on CUDA."""
    dev = _coerce_device(device)
    use_scaler = is_amp_supported(dev) if enabled is None else (enabled and dev.type == "cuda")
    return torch.amp.GradScaler(device=dev.type if dev.type == "cuda" else "cuda", enabled=use_scaler)


def pin_memory_enabled(device: Optional[Union[torch.device, str]] = None) -> bool:
    """Pin DataLoader memory only when transferring tensors to a CUDA device."""
    dev = _coerce_device(device)
    return dev.type == "cuda" and is_cuda_available()


def recommend_batch_size(
    default_gpu_batch: int = 32,
    default_cpu_batch: int = 8,
    device: Optional[Union[torch.device, str]] = None,
    min_batch_size: int = 1,
) -> int:
    """Choose a memory-safe batch size based on available VRAM or system RAM."""
    dev = _coerce_device(device)
    if dev.type == "cuda" and is_cuda_available():
        mem = get_device_memory_info(dev)
        vram_gb = float(mem.get("vram_total_gb", 0.0))
        if vram_gb <= 4.5:
            return max(min_batch_size, min(default_gpu_batch, 8))
        if vram_gb <= 8.5:
            return max(min_batch_size, min(default_gpu_batch, 16))
        return max(min_batch_size, default_gpu_batch)

    total_ram_gb, avail_ram_gb = get_system_memory_gb()
    effective_ram = avail_ram_gb if avail_ram_gb > 0 else total_ram_gb
    if effective_ram > 0 and effective_ram < 5.0:
        return max(min_batch_size, min(default_cpu_batch, 4))
    return max(min_batch_size, default_cpu_batch)


def recommend_num_workers(
    max_workers: int = 4,
    device: Optional[Union[torch.device, str]] = None,
) -> int:
    """Choose a safe DataLoader ``num_workers`` for the host OS and RAM."""
    dev = _coerce_device(device)
    cpu_count = os.cpu_count() or 1
    total_ram_gb, _ = get_system_memory_gb()

    # On Windows CPU-only low-RAM environments, multiprocessing spawns extra Python
    # processes that duplicate memory; 0 workers avoids IPC and RAM overhead.
    if platform.system() == "Windows" and dev.type == "cpu" and (total_ram_gb <= 10.0 or cpu_count <= 4):
        return 0
    return max(0, min(max_workers, max(1, cpu_count - 1)))
