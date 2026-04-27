from __future__ import annotations

import contextlib
import contextvars

_run_id_var: contextvars.ContextVar[str | None] = contextvars.ContextVar("run_id", default=None)


def get_run_id() -> str | None:
    return _run_id_var.get()


@contextlib.contextmanager
def log_run_context(run_id: str):
    token = _run_id_var.set(run_id)
    try:
        yield
    finally:
        _run_id_var.reset(token)

