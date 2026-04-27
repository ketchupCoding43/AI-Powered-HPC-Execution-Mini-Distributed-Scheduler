from __future__ import annotations

import logging
import re

logger = logging.getLogger(__name__)


def translate_code(code: str, target: str) -> dict:
    logger.info("Translator start (target=%s).", target)
    translated = code
    notes: list[str] = []

    if target.upper() == "GPU":
        translated, did_numpy = _numpy_to_cupy(translated)
        if did_numpy:
            notes.append("Rewrote NumPy imports/usages to CuPy where possible.")
        else:
            notes.append("No NumPy usage detected to convert to CuPy.")

        translated = _append_cupy_synchronize(translated)
        notes.append("Appended a CuPy stream synchronize to make timing less misleading.")
    else:
        notes.append("No GPU translation applied (predicted CPU).")

    out = {"code": translated, "notes": notes}
    logger.info("Translator notes: %s", notes)
    return out


def _numpy_to_cupy(code: str) -> tuple[str, bool]:
    did_any = False

    # import numpy as np  -> import cupy as cp ; and replace np. -> cp.
    code2, n1 = re.subn(r"^\s*import\s+numpy\s+as\s+(\w+)\s*$", r"import cupy as \1", code, flags=re.MULTILINE)
    if n1:
        did_any = True

    # import numpy -> import cupy as numpy (keeps references, not ideal but functional)
    code3, n2 = re.subn(r"^\s*import\s+numpy\s*$", "import cupy as numpy", code2, flags=re.MULTILINE)
    if n2:
        did_any = True

    # from numpy import ... is left as-is (hard to convert safely)
    if re.search(r"^\s*from\s+numpy\s+import\s+", code3, flags=re.MULTILINE):
        # keep it but flag
        did_any = True

    # Replace explicit numpy. -> cupy.
    code4, n3 = re.subn(r"\bnumpy\.", "cupy.", code3)
    if n3:
        did_any = True

    # Ensure cupy is importable if we used it.
    if "cupy." in code4 and not re.search(r"^\s*import\s+cupy\b", code4, flags=re.MULTILINE):
        code4 = "import cupy\n" + code4
        did_any = True

    return code4, did_any


def _append_cupy_synchronize(code: str) -> str:
    sync_snippet = "\n\ntry:\n    import cupy as _cp\n    _cp.cuda.Stream.null.synchronize()\nexcept Exception:\n    pass\n"
    if "_cp.cuda.Stream.null.synchronize" in code:
        return code
    return code.rstrip() + sync_snippet
