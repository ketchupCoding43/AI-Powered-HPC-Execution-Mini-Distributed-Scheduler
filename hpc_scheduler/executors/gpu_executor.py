from __future__ import annotations

import logging
import re

from ..config import gpu_available
from ..models import ExecutionResult
from .base_executor import run_code_subprocess

logger = logging.getLogger(__name__)


def execute(code: str, *, node_id: str | None, timeout_s: float) -> ExecutionResult:
    logger.info("GPU executor start.")
    if not gpu_available():
        return ExecutionResult(
            ok=False,
            device="GPU",
            node_id=node_id,
            returncode=None,
            stdout="",
            stderr="CuPy/CUDA not available on this machine.",
            timeout=False,
            end_to_end_s=None,
            fair_s=None,
            load_s=None,
            mode="unavailable",
            error="GPU unavailable",
        )

    translated = _numpy_to_cupy(code)
    translated = _append_sync(translated)
    out = run_code_subprocess(translated, label="gpu", timeout_s=timeout_s, device="gpu")
    return ExecutionResult(
        ok=out.ok,
        device="GPU",
        node_id=node_id,
        returncode=out.returncode,
        stdout=out.stdout,
        stderr=out.stderr,
        timeout=out.timeout,
        end_to_end_s=out.end_to_end_s,
        fair_s=out.fair_s,
        load_s=out.load_s,
        mode=out.mode,
        error=out.error,
    )


def _numpy_to_cupy(code: str) -> str:
    # Simple best-effort rewrite; keeps project demo-friendly.
    code2, _ = re.subn(r"^\s*import\s+numpy\s+as\s+(\w+)\s*$", r"import cupy as \1", code, flags=re.MULTILINE)
    code3, _ = re.subn(r"^\s*import\s+numpy\s*$", "import cupy as numpy", code2, flags=re.MULTILINE)
    code4, _ = re.subn(r"\bnumpy\.", "cupy.", code3)
    if "cupy." in code4 and not re.search(r"^\s*import\s+cupy\b", code4, flags=re.MULTILINE):
        code4 = "import cupy\n" + code4
    return code4


def _append_sync(code: str) -> str:
    snippet = "\n\ntry:\n    import cupy as _cp\n    _cp.cuda.Stream.null.synchronize()\nexcept Exception:\n    pass\n"
    if "_cp.cuda.Stream.null.synchronize" in code:
        return code
    return code.rstrip() + snippet

