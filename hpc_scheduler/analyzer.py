from __future__ import annotations

import ast
import logging
import re

from .models import CodeFeatures

logger = logging.getLogger(__name__)


class _Visitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.loop_count = 0
        self.matrix_ops = 0
        self.array_ops = 0
        self.large_constants = 0
        self.imports: set[str] = set()
        self.cuda_hint = False

    def visit_For(self, node: ast.For) -> None:  # noqa: N802
        self.loop_count += 1
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:  # noqa: N802
        self.loop_count += 1
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for a in node.names:
            self.imports.add(a.name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        if node.module:
            self.imports.add(node.module)
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:  # noqa: N802
        if isinstance(node.op, ast.MatMult):
            self.matrix_ops += 1
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        name = _full_attr(node.func) or ""
        lowered = name.lower()
        if any(k in lowered for k in (".dot", ".matmul", ".einsum")):
            self.matrix_ops += 1
        if any(k in lowered for k in (".array", ".zeros", ".ones", ".rand", ".random")):
            self.array_ops += 1
        if ".cuda" in lowered:
            self.cuda_hint = True
        for kw in node.keywords or []:
            if kw.arg == "device" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                if "cuda" in kw.value.value.lower():
                    self.cuda_hint = True
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:  # noqa: N802
        if isinstance(node.value, int) and node.value >= 100_000:
            self.large_constants += 1
        self.generic_visit(node)


def analyze(code: str) -> CodeFeatures:
    logger.info("Analyzer start (code_chars=%s).", len(code))
    low = code.lower()

    # Text hints catch GPU libs referenced inside strings (e.g., subprocess script builders).
    text_numpy = "numpy" in low
    text_cupy = "cupy" in low
    text_torch = "torch" in low
    text_cuda = "cuda" in low

    visitor = _Visitor()
    try:
        tree = ast.parse(code)
        visitor.visit(tree)
    except SyntaxError:
        logger.warning("Analyzer SyntaxError; using text-only hints.")

    uses_numpy = text_numpy or any(i.split(".")[0] == "numpy" for i in visitor.imports)
    uses_cupy = text_cupy or any(i.split(".")[0] == "cupy" for i in visitor.imports)
    uses_torch = text_torch or any(i.split(".")[0] == "torch" for i in visitor.imports)
    uses_cuda_hint = text_cuda or visitor.cuda_hint

    intensity = _estimate_intensity(
        loop_count=visitor.loop_count,
        matrix_ops=visitor.matrix_ops,
        array_ops=visitor.array_ops,
        large_constants=visitor.large_constants,
        code=code,
    )

    out = CodeFeatures(
        loop_count=visitor.loop_count,
        uses_numpy=uses_numpy,
        uses_cupy=uses_cupy,
        uses_torch=uses_torch,
        uses_cuda_hint=uses_cuda_hint,
        matrix_ops=visitor.matrix_ops,
        array_ops=visitor.array_ops,
        large_constants=visitor.large_constants,
        estimated_intensity=intensity,
    )
    logger.info("Analyzer features: %s", out.__dict__)
    return out


def _estimate_intensity(*, loop_count: int, matrix_ops: int, array_ops: int, large_constants: int, code: str) -> str:
    score = 0
    score += 4 * matrix_ops
    score += 1 * array_ops
    score += 2 * large_constants
    score += 1 if loop_count >= 2 else 0

    # Heuristic: big matrix sizes like 2000, 4096, etc.
    if re.search(r"\b(1024|1500|2000|2048|3000|4096|5000)\b", code):
        score += 3

    if score >= 8:
        return "high"
    if score >= 4:
        return "medium"
    return "low"


def _full_attr(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _full_attr(node.value)
        if not base:
            return None
        return f"{base}.{node.attr}"
    return None

