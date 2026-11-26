"""CPU thread configuration, RAM resource monitor, and atomic checkpoint helpers."""

from __future__ import annotations

import gc
import json
import logging
import os
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Optional, Union

import torch

from src.utils.device import get_system_memory_gb

logger = logging.getLogger("boneguard.resource_monitor")


def configure_cpu_environment(
    num_threads: int = 2,
    num_interop_threads: int = 1,
) -> Dict[str, Any]:
    """Configure deterministic low-RAM CPU thread limits for PyTorch and BLAS."""
    os.environ["OMP_NUM_THREADS"] = str(int(num_threads))
    os.environ["MKL_NUM_THREADS"] = str(int(num_threads))
    os.environ["OPENBLAS_NUM_THREADS"] = str(int(num_interop_threads))
    os.environ["BONEGUARD_DEVICE"] = "cpu"

    torch.set_num_threads(int(num_threads))
    interop_applied = False
    try:
        if torch.get_num_interop_threads() != int(num_interop_threads):
            torch.set_num_interop_threads(int(num_interop_threads))
        interop_applied = True
    except RuntimeError as exc:
        logger.debug("torch.set_num_interop_threads(%d) skipped safely: %s", num_interop_threads, exc)

    return {
        "device": "cpu",
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "interop_applied": interop_applied,
        "OMP_NUM_THREADS": os.environ["OMP_NUM_THREADS"],
        "MKL_NUM_THREADS": os.environ["MKL_NUM_THREADS"],
        "OPENBLAS_NUM_THREADS": os.environ["OPENBLAS_NUM_THREADS"],
    }


@dataclass(frozen=True)
class MemorySnapshot:
    """Point-in-time host and process memory snapshot."""

    ram_total_gb: float
    ram_available_gb: float
    ram_used_percent: float
    process_rss_mb: float

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def get_memory_snapshot() -> MemorySnapshot:
    """Inspect current system RAM and current Python process RSS."""
    rss_mb = 0.0
    try:
        import psutil  # type: ignore[import-not-found]

        vm = psutil.virtual_memory()
        proc = psutil.Process(os.getpid())
        rss_mb = round(proc.memory_info().rss / (1024.0 * 1024.0), 2)
        return MemorySnapshot(
            ram_total_gb=round(vm.total / (1024.0**3), 3),
            ram_available_gb=round(vm.available / (1024.0**3), 3),
            ram_used_percent=round(float(vm.percent), 2),
            process_rss_mb=rss_mb,
        )
    except Exception:
        total_gb, avail_gb = get_system_memory_gb()
        used_pct = ((total_gb - avail_gb) / total_gb * 100.0) if total_gb > 0 else 0.0
        return MemorySnapshot(
            ram_total_gb=round(total_gb, 3),
            ram_available_gb=round(avail_gb, 3),
            ram_used_percent=round(used_pct, 2),
            process_rss_mb=rss_mb,
        )


@dataclass(frozen=True)
class ResourceCheckResult:
    """Decision returned by ``ResourceMonitor.check()``."""

    ok: bool
    should_warn: bool
    should_stop: bool
    reason: Optional[str]
    snapshot: MemorySnapshot


class ResourceMonitor:
    """Monitors system RAM usage and signals graceful stop + checkpoint when RAM is high."""

    def __init__(
        self,
        warn_ram_percent: float = 80.0,
        stop_ram_percent: float = 85.0,
        min_available_ram_mb: float = 350.0,
    ) -> None:
        self.warn_ram_percent = float(warn_ram_percent)
        self.stop_ram_percent = float(stop_ram_percent)
        self.min_available_ram_mb = float(min_available_ram_mb)
        self.peak_ram_percent: float = 0.0
        self.peak_rss_mb: float = 0.0
        self.warnings_emitted: int = 0

    def check(self, collect_on_pressure: bool = True) -> ResourceCheckResult:
        """Check current RAM usage, optionally running GC before triggering hard stop."""
        snap = get_memory_snapshot()
        self.peak_ram_percent = max(self.peak_ram_percent, snap.ram_used_percent)
        self.peak_rss_mb = max(self.peak_rss_mb, snap.process_rss_mb)

        avail_mb = snap.ram_available_gb * 1024.0
        if collect_on_pressure and (
            snap.ram_used_percent >= self.stop_ram_percent
            or (snap.ram_total_gb > 0 and avail_mb < self.min_available_ram_mb)
        ):
            gc.collect()
            snap = get_memory_snapshot()
            self.peak_ram_percent = max(self.peak_ram_percent, snap.ram_used_percent)
            self.peak_rss_mb = max(self.peak_rss_mb, snap.process_rss_mb)
            avail_mb = snap.ram_available_gb * 1024.0

        if snap.ram_used_percent >= self.stop_ram_percent or (
            snap.ram_total_gb > 0 and avail_mb < self.min_available_ram_mb
        ):
            reason = (
                f"System RAM threshold exceeded (used={snap.ram_used_percent:.1f}% >= "
                f"stop={self.stop_ram_percent:.1f}%, available={avail_mb:.0f} MB, "
                f"process_rss={snap.process_rss_mb:.1f} MB). Stopping gracefully after checkpoint."
            )
            logger.warning(reason)
            self.warnings_emitted += 1
            return ResourceCheckResult(
                ok=False,
                should_warn=True,
                should_stop=True,
                reason=reason,
                snapshot=snap,
            )

        if snap.ram_used_percent >= self.warn_ram_percent:
            reason = (
                f"High system RAM usage warning: {snap.ram_used_percent:.1f}% "
                f"(available={avail_mb:.0f} MB, process_rss={snap.process_rss_mb:.1f} MB)."
            )
            logger.warning(reason)
            self.warnings_emitted += 1
            return ResourceCheckResult(
                ok=True,
                should_warn=True,
                should_stop=False,
                reason=reason,
                snapshot=snap,
            )

        return ResourceCheckResult(
            ok=True,
            should_warn=False,
            should_stop=False,
            reason=None,
            snapshot=snap,
        )

    def summary(self) -> Dict[str, Any]:
        snap = get_memory_snapshot()
        return {
            "warn_ram_percent": self.warn_ram_percent,
            "stop_ram_percent": self.stop_ram_percent,
            "min_available_ram_mb": self.min_available_ram_mb,
            "peak_ram_percent": round(self.peak_ram_percent, 2),
            "peak_rss_mb": round(self.peak_rss_mb, 2),
            "warnings_emitted": int(self.warnings_emitted),
            "final_snapshot": snap.to_dict(),
        }


def atomic_torch_save(payload: Any, target_path: Union[str, Path]) -> Path:
    """Atomically write a PyTorch checkpoint via temporary file + os.replace."""
    dst = Path(target_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dst.stem + "_", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dst


def atomic_json_save(payload: Any, target_path: Union[str, Path], indent: int = 2) -> Path:
    """Atomically write a JSON file via temporary file + os.replace."""
    dst = Path(target_path)
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=dst.stem + "_", suffix=".tmp", dir=str(dst.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with open(tmp_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=indent)
        os.replace(tmp_path, dst)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise
    return dst
