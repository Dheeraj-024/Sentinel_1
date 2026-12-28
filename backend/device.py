"""Hardware device detection tailored for macOS Apple Silicon (MPS -> CPU fallback)."""

from __future__ import annotations

import logging
import platform
from dataclasses import dataclass

logger = logging.getLogger("sentinel.device")


@dataclass(frozen=True)
class DeviceInfo:
    device: str  # "mps" | "cpu"
    mps_available: bool
    mps_built: bool
    reason: str
    platform_machine: str
    os_name: str


def detect_device(preferred: str = "auto") -> DeviceInfo:
    """Detect best available Apple Silicon device without CUDA dependencies.

    Args:
        preferred: "auto", "mps", or "cpu".
    """
    preferred_norm = (preferred or "auto").strip().lower()
    machine = platform.machine()
    os_name = platform.system()

    mps_built = False
    mps_available = False
    torch_error: str | None = None

    try:
        import torch

        mps_built = bool(getattr(torch.backends, "mps", None) and torch.backends.mps.is_built())
        mps_available = bool(
            getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        )
    except Exception as exc:  # pragma: no cover - defensive when torch missing
        torch_error = str(exc)
        logger.warning("Failed to inspect PyTorch MPS availability: %s", exc)

    if preferred_norm == "cpu":
        info = DeviceInfo(
            device="cpu",
            mps_available=mps_available,
            mps_built=mps_built,
            reason="Explicitly configured for CPU execution.",
            platform_machine=machine,
            os_name=os_name,
        )
    elif preferred_norm == "mps":
        if mps_available:
            info = DeviceInfo(
                device="mps",
                mps_available=True,
                mps_built=mps_built,
                reason="Apple Silicon MPS backend is available and selected.",
                platform_machine=machine,
                os_name=os_name,
            )
        else:
            info = DeviceInfo(
                device="cpu",
                mps_available=False,
                mps_built=mps_built,
                reason=f"MPS requested but unavailable ({torch_error or 'falling back to CPU'}).",
                platform_machine=machine,
                os_name=os_name,
            )
    else:
        if mps_available:
            info = DeviceInfo(
                device="mps",
                mps_available=True,
                mps_built=mps_built,
                reason="Auto-selected Apple Silicon MPS backend.",
                platform_machine=machine,
                os_name=os_name,
            )
        else:
            info = DeviceInfo(
                device="cpu",
                mps_available=False,
                mps_built=mps_built,
                reason=f"MPS unavailable ({torch_error or 'using CPU fallback'}).",
                platform_machine=machine,
                os_name=os_name,
            )

    logger.info(
        "Selected inference device=%s (os=%s, arch=%s, mps_built=%s, mps_available=%s) — %s",
        info.device,
        info.os_name,
        info.platform_machine,
        info.mps_built,
        info.mps_available,
        info.reason,
    )
    return info
