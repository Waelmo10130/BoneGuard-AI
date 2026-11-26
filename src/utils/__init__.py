"""Shared infrastructure utilities for BoneGuard AI."""

from src.utils.device import (
    DeviceInfo,
    amp_autocast,
    clear_device_cache,
    create_grad_scaler,
    get_device,
    get_device_info,
    get_device_memory_info,
    get_system_memory_gb,
    is_amp_supported,
    is_cuda_available,
    pin_memory_enabled,
    recommend_batch_size,
    recommend_num_workers,
)
from src.utils.logging import configure_logging, get_logger
from src.utils.reproducibility import (
    get_reproducibility_state,
    get_torch_generator,
    seed_worker,
    set_seed,
)

__all__ = [
    "DeviceInfo",
    "amp_autocast",
    "clear_device_cache",
    "configure_logging",
    "create_grad_scaler",
    "get_device",
    "get_device_info",
    "get_device_memory_info",
    "get_logger",
    "get_reproducibility_state",
    "get_system_memory_gb",
    "get_torch_generator",
    "is_amp_supported",
    "is_cuda_available",
    "pin_memory_enabled",
    "recommend_batch_size",
    "recommend_num_workers",
    "seed_worker",
    "set_seed",
]
