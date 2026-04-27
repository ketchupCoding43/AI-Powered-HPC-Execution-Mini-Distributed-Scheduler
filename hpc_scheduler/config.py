from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AppConfig:
    exec_timeout_s: float = 15.0
    max_code_chars: int = 80000
    cpu_nodes: int = 2
    gpu_nodes: int = 1


def gpu_available() -> bool:
    try:
        import cupy as cp  # type: ignore

        try:
            # If CUDA is missing/misconfigured, this can throw.
            return int(cp.cuda.runtime.getDeviceCount()) > 0
        except Exception:
            return False
    except Exception:
        return False

