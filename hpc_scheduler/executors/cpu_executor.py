from __future__ import annotations

import logging

from ..models import ExecutionResult
from .base_executor import run_code_subprocess

logger = logging.getLogger(__name__)


def execute(code: str, *, node_id: str | None, timeout_s: float) -> ExecutionResult:
    logger.info("CPU executor start.")
    out = run_code_subprocess(code, label="cpu", timeout_s=timeout_s, device="cpu")
    return ExecutionResult(
        ok=out.ok,
        device="CPU",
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

