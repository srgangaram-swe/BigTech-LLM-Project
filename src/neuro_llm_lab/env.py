"""Hardware / device resolution and environment fingerprinting.

Everything here degrades gracefully: the default device is ``auto`` which
prefers CUDA, then Apple MPS, then CPU. Hardware metadata is captured per run
for the experiment tracker so results are attributable to a machine.
"""

from __future__ import annotations

import platform
from dataclasses import asdict, dataclass

import torch


@dataclass
class HardwareInfo:
    python: str
    platform: str
    processor: str
    cpu_count: int
    torch_version: str
    device: str
    cuda_available: bool
    mps_available: bool
    gpu_name: str | None

    def to_dict(self) -> dict:
        return asdict(self)


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve a torch.device from a request string.

    ``auto`` -> cuda if available, else mps (Apple Silicon), else cpu.
    """
    requested = (requested or "auto").lower()
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(requested)


def amp_supported(device: torch.device) -> bool:
    """Whether autocast mixed precision is worth enabling on this device."""
    try:
        import torch  # noqa: F401
    except ImportError:  # pragma: no cover
        return False
    return getattr(device, "type", "cpu") == "cuda"


def collect_hardware_info(device: torch.device | None = None) -> HardwareInfo:
    """Snapshot the runtime environment for experiment provenance."""
    import os

    import torch

    if device is None:
        device = resolve_device("auto")
    cuda = torch.cuda.is_available()
    mps = bool(
        getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available()
    )
    gpu_name = torch.cuda.get_device_name(0) if cuda else None
    return HardwareInfo(
        python=platform.python_version(),
        platform=platform.platform(),
        processor=platform.processor() or platform.machine(),
        cpu_count=os.cpu_count() or 1,
        torch_version=torch.__version__,
        device=str(device),
        cuda_available=cuda,
        mps_available=mps,
        gpu_name=gpu_name,
    )
