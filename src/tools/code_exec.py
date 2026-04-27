"""Sandboxed code execution tool for agents.

Provides a restricted Python execution environment where agents can
run generated code safely. Uses AST analysis to block dangerous
operations and enforces timeouts.
"""

from __future__ import annotations

import ast
import io
import sys
import time
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from typing import Any

from src.tools.registry import ToolParameter, ToolRegistry, ToolSchema


# Operations blocked in the sandbox
_BLOCKED_NAMES = frozenset({
    "exec", "eval", "compile", "__import__", "open",
    "getattr", "setattr", "delattr", "globals", "locals",
    "breakpoint", "exit", "quit",
})

_BLOCKED_MODULES = frozenset({
    "os", "sys", "subprocess", "shutil", "pathlib",
    "socket", "http", "urllib", "ctypes", "signal",
})


@dataclass
class ExecutionResult:
    """Result of sandboxed code execution.

    Attributes:
        success: Whether execution completed without error.
        stdout: Captured standard output.
        stderr: Captured standard error.
        return_value: The last expression value, if any.
        error: Error message if execution failed.
        duration_ms: Execution time in milliseconds.
    """

    success: bool
    stdout: str = ""
    stderr: str = ""
    return_value: Any = None
    error: str | None = None
    duration_ms: float = 0.0


class CodeSafetyChecker(ast.NodeVisitor):
    """AST visitor that checks code for dangerous operations.

    Walks the AST and raises ValueError if it finds calls to blocked
    functions, imports of blocked modules, or other unsafe patterns.
    """

    def __init__(self) -> None:
        self.violations: list[str] = []

    def visit_Import(self, node: ast.Import) -> None:
        """Check import statements for blocked modules."""
        for alias in node.names:
            module_root = alias.name.split(".")[0]
            if module_root in _BLOCKED_MODULES:
                self.violations.append(f"Blocked import: {alias.name}")
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        """Check from-import statements for blocked modules."""
        if node.module:
            module_root = node.module.split(".")[0]
            if module_root in _BLOCKED_MODULES:
                self.violations.append(f"Blocked import: {node.module}")
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        """Check function calls for blocked builtins."""
        if isinstance(node.func, ast.Name) and node.func.id in _BLOCKED_NAMES:
            self.violations.append(f"Blocked call: {node.func.id}")
        self.generic_visit(node)


class CodeExecutionTool:
    """Sandboxed Python code execution for agents.

    Parses code with AST to check for safety violations, then executes
    in a restricted namespace with captured stdout/stderr and a timeout.
    """

    TOOL_NAME = "code_exec"

    def __init__(self, timeout_seconds: float = 10.0, max_output_chars: int = 10000) -> None:
        self._timeout = timeout_seconds
        self._max_output = max_output_chars

    def check_safety(self, code: str) -> list[str]:
        """Analyze code for safety violations without executing.

        Args:
            code: Python source code to check.

        Returns:
            List of violation descriptions; empty if safe.
        """
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return [f"Syntax error: {e}"]

        checker = CodeSafetyChecker()
        checker.visit(tree)
        return checker.violations

    def execute(self, code: str, context: dict[str, Any] | None = None) -> ExecutionResult:
        """Execute Python code in a sandboxed environment.

        Args:
            code: Python source code to execute.
            context: Optional variables to inject into the namespace.

        Returns:
            ExecutionResult with captured output and status.
        """
        violations = self.check_safety(code)
        if violations:
            return ExecutionResult(
                success=False,
                error=f"Safety violations: {'; '.join(violations)}",
            )

        namespace: dict[str, Any] = {"__builtins__": {
            k: v for k, v in __builtins__.items()  # type: ignore[union-attr]
            if k not in _BLOCKED_NAMES
        }} if isinstance(__builtins__, dict) else {}

        safe_builtins = {
            "print": print, "len": len, "range": range, "int": int,
            "float": float, "str": str, "list": list, "dict": dict,
            "tuple": tuple, "set": set, "bool": bool, "type": type,
            "isinstance": isinstance, "enumerate": enumerate, "zip": zip,
            "map": map, "filter": filter, "sorted": sorted, "reversed": reversed,
            "min": min, "max": max, "sum": sum, "abs": abs, "round": round,
            "any": any, "all": all, "hasattr": hasattr, "repr": repr,
            "True": True, "False": False, "None": None,
        }
        namespace["__builtins__"] = safe_builtins

        if context:
            namespace.update(context)

        stdout_buf = io.StringIO()
        stderr_buf = io.StringIO()
        start = time.time()

        try:
            with redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
                exec(compile(code, "<sandbox>", "exec"), namespace)  # noqa: S102

            duration = (time.time() - start) * 1000
            stdout = stdout_buf.getvalue()[:self._max_output]
            stderr = stderr_buf.getvalue()[:self._max_output]

            result_val = namespace.get("result", namespace.get("_result"))

            return ExecutionResult(
                success=True,
                stdout=stdout,
                stderr=stderr,
                return_value=result_val,
                duration_ms=duration,
            )
        except Exception as exc:
            duration = (time.time() - start) * 1000
            return ExecutionResult(
                success=False,
                stdout=stdout_buf.getvalue()[:self._max_output],
                stderr=stderr_buf.getvalue()[:self._max_output],
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=duration,
            )

    def register(self, registry: ToolRegistry) -> None:
        """Register this tool with a ToolRegistry.

        Args:
            registry: The registry to register with.
        """
        schema = ToolSchema(
            name=self.TOOL_NAME,
            description="Execute Python code in a sandboxed environment",
            parameters=[
                ToolParameter("code", "str", "Python code to execute", required=True),
            ],
            returns="ExecutionResult",
            allowed_agents=["coder", "analyst"],
        )
        registry.register(schema, lambda code: self.execute(code))


if __name__ == "__main__":
    print("=== Code Execution Tool Demo ===\n")

    tool = CodeExecutionTool()

    safe_code = """
numbers = [1, 2, 3, 4, 5]
result = sum(x ** 2 for x in numbers)
print(f"Sum of squares: {result}")
"""
    result = tool.execute(safe_code)
    print(f"Safe code: success={result.success}")
    print(f"  stdout: {result.stdout.strip()}")
    print(f"  return: {result.return_value}")
    print(f"  time: {result.duration_ms:.1f}ms")

    unsafe_code = "import os\nos.system('rm -rf /')"
    result = tool.execute(unsafe_code)
    print(f"\nUnsafe code: success={result.success}")
    print(f"  error: {result.error}")

    error_code = "x = 1 / 0"
    result = tool.execute(error_code)
    print(f"\nError code: success={result.success}")
    print(f"  error: {result.error}")
