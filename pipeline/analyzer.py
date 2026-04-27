from __future__ import annotations

import ast
import logging
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class CodeFeatures:
    num_loops: int
    uses_numpy: bool
    uses_cupy: bool
    uses_torch: bool
    uses_cuda_hint: bool
    matrix_ops: bool
    data_size: int | None

    def to_dict(self) -> dict:
        return {
            "num_loops": self.num_loops,
            "uses_numpy": self.uses_numpy,
            "uses_cupy": self.uses_cupy,
            "uses_torch": self.uses_torch,
            "uses_cuda_hint": self.uses_cuda_hint,
            "matrix_ops": self.matrix_ops,
            "data_size": self.data_size,
        }


class _Analyzer(ast.NodeVisitor):
    def __init__(self) -> None:
        self.num_loops = 0
        self.imported_numpy_aliases: set[str] = set()
        self.imported_cupy_aliases: set[str] = set()
        self.imported_torch_aliases: set[str] = set()
        self.uses_cuda_hint = False
        self.matrix_ops = False
        self.data_size: int | None = None

    def visit_For(self, node: ast.For) -> None:  # noqa: N802
        self.num_loops += 1
        self._maybe_extract_range_size(node.iter)
        self.generic_visit(node)

    def visit_While(self, node: ast.While) -> None:  # noqa: N802
        self.num_loops += 1
        self.generic_visit(node)

    def visit_Import(self, node: ast.Import) -> None:  # noqa: N802
        for alias in node.names:
            if alias.name == "numpy":
                self.imported_numpy_aliases.add(alias.asname or "numpy")
            if alias.name == "cupy":
                self.imported_cupy_aliases.add(alias.asname or "cupy")
            if alias.name == "torch":
                self.imported_torch_aliases.add(alias.asname or "torch")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:  # noqa: N802
        if node.module == "numpy":
            self.imported_numpy_aliases.add("numpy")
        if node.module == "cupy":
            self.imported_cupy_aliases.add("cupy")
        if node.module == "torch":
            self.imported_torch_aliases.add("torch")
        self.generic_visit(node)

    def visit_BinOp(self, node: ast.BinOp) -> None:  # noqa: N802
        if isinstance(node.op, ast.MatMult):
            self.matrix_ops = True
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        # Detect dot/matmul/einsum calls: np.dot(...), numpy.matmul(...), etc.
        func_name = _full_attr_name(node.func)
        if func_name:
            lowered = func_name.lower()
            if any(k in lowered for k in (".dot", ".matmul", ".einsum")):
                if self._is_numpy_qualified(func_name):
                    self.matrix_ops = True
            if ".cuda" in lowered:
                self.uses_cuda_hint = True

        # Detect device='cuda' or 'cuda' literals (torch style).
        for kw in node.keywords or []:
            if kw.arg == "device" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                if "cuda" in kw.value.value.lower():
                    self.uses_cuda_hint = True
        self.generic_visit(node)

    def _is_numpy_qualified(self, func_name: str) -> bool:
        root = func_name.split(".", 1)[0]
        return root in self.imported_numpy_aliases or root == "numpy"

    def _maybe_extract_range_size(self, expr: ast.AST) -> None:
        if self.data_size is not None:
            return
        if not isinstance(expr, ast.Call):
            return
        if not isinstance(expr.func, ast.Name) or expr.func.id != "range":
            return
        if not expr.args:
            return
        size = _maybe_int(expr.args[0])
        if size is not None and size > 0:
            self.data_size = size


def analyze_code(code: str) -> dict:
    logger.info("Analyzer start (code_chars=%s).", len(code))
    code_lower = code.lower()
    text_uses_numpy = "numpy" in code_lower
    text_uses_cupy = "cupy" in code_lower
    text_uses_torch = "torch" in code_lower
    text_cuda_hint = "cuda" in code_lower

    try:
        tree = ast.parse(code)
    except SyntaxError:
        logger.warning("Analyzer failed to parse code (SyntaxError).")
        return CodeFeatures(
            num_loops=0,
            uses_numpy=text_uses_numpy,
            uses_cupy=text_uses_cupy,
            uses_torch=text_uses_torch,
            uses_cuda_hint=text_cuda_hint,
            matrix_ops=False,
            data_size=None,
        ).to_dict()

    analyzer = _Analyzer()
    analyzer.visit(tree)
    uses_numpy = len(analyzer.imported_numpy_aliases) > 0
    uses_cupy = len(analyzer.imported_cupy_aliases) > 0
    uses_torch = len(analyzer.imported_torch_aliases) > 0
    # Text hints catch cases where GPU libs are referenced inside strings
    # (e.g., code that builds a subprocess script).
    uses_numpy = uses_numpy or text_uses_numpy
    uses_cupy = uses_cupy or text_uses_cupy
    uses_torch = uses_torch or text_uses_torch
    uses_cuda_hint = analyzer.uses_cuda_hint or text_cuda_hint
    features = CodeFeatures(
        num_loops=analyzer.num_loops,
        uses_numpy=uses_numpy,
        uses_cupy=uses_cupy,
        uses_torch=uses_torch,
        uses_cuda_hint=uses_cuda_hint,
        matrix_ops=analyzer.matrix_ops,
        data_size=analyzer.data_size,
    ).to_dict()
    logger.info("Analyzer features: %s", features)
    return features


def _full_attr_name(node: ast.AST) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _full_attr_name(node.value)
        if not base:
            return None
        return f"{base}.{node.attr}"
    return None


def _maybe_int(node: ast.AST) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int):
        return int(node.value)
    return None
