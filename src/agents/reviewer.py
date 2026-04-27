"""Code review specialist agent.

Analyzes code for quality, security, style, and correctness issues.
Produces structured review reports with severity-rated findings and
actionable suggestions.
"""

from __future__ import annotations

import ast
import re
from typing import Any

from src.agents.base_agent import AgentCapability, BaseAgent, TaskResult
from src.communication.protocol import MessageBus
from src.logging.trace import ExecutionTrace
from src.memory.shared_memory import SharedMemory
from src.tools.registry import ToolRegistry


class ReviewFinding:
    """A single finding from a code review.

    Attributes:
        severity: One of 'critical', 'warning', 'info'.
        category: Finding category (e.g., 'security', 'style').
        message: Description of the issue.
        line: Line number where the issue was found, if applicable.
        suggestion: Recommended fix.
    """

    def __init__(
        self,
        severity: str,
        category: str,
        message: str,
        line: int | None = None,
        suggestion: str = "",
    ) -> None:
        self.severity = severity
        self.category = category
        self.message = message
        self.line = line
        self.suggestion = suggestion

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "severity": self.severity,
            "category": self.category,
            "message": self.message,
            "line": self.line,
            "suggestion": self.suggestion,
        }


class ReviewerAgent(BaseAgent):
    """Specialist agent for code review and quality analysis.

    Performs static analysis on Python code to detect security issues,
    style problems, complexity concerns, and missing documentation.
    """

    DEFAULT_CAPABILITIES = [
        AgentCapability("code_review", "Review code for quality and issues", 0.9),
        AgentCapability("security_audit", "Check for security vulnerabilities", 0.85),
        AgentCapability("style_check", "Verify code style and conventions", 0.8),
    ]

    def __init__(
        self,
        agent_id: str = "reviewer",
        name: str = "Reviewer Agent",
        tool_registry: ToolRegistry | None = None,
        shared_memory: SharedMemory | None = None,
        message_bus: MessageBus | None = None,
        trace: ExecutionTrace | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            capabilities=self.DEFAULT_CAPABILITIES,
            tool_registry=tool_registry,
            shared_memory=shared_memory,
            message_bus=message_bus,
            trace=trace,
        )

    def process_task(self, task: dict[str, Any]) -> TaskResult:
        """Process a review task.

        Args:
            task: Task with 'code' to review and optional 'focus'
                  ('security', 'style', 'all').

        Returns:
            TaskResult with review findings.
        """
        code = task.get("code", "")
        if not code:
            if self._tools:
                path = task.get("file_path", "")
                if path:
                    result = self.use_tool("file_read", path=path)
                    if result.success:
                        code = result.output
            if not code:
                return TaskResult(success=False, error="No code provided for review")

        focus = task.get("focus", "all")
        findings: list[ReviewFinding] = []

        if focus in ("all", "syntax"):
            findings.extend(self._check_syntax(code))
        if focus in ("all", "security"):
            findings.extend(self._check_security(code))
        if focus in ("all", "style"):
            findings.extend(self._check_style(code))
        if focus in ("all", "complexity"):
            findings.extend(self._check_complexity(code))

        report = {
            "total_findings": len(findings),
            "critical": sum(1 for f in findings if f.severity == "critical"),
            "warnings": sum(1 for f in findings if f.severity == "warning"),
            "info": sum(1 for f in findings if f.severity == "info"),
            "findings": [f.to_dict() for f in findings],
            "approved": all(f.severity != "critical" for f in findings),
        }

        self.write_memory("last_review", report, namespace=self.agent_id)
        return TaskResult(success=True, output=report)

    def _check_syntax(self, code: str) -> list[ReviewFinding]:
        """Check for syntax errors."""
        try:
            ast.parse(code)
            return []
        except SyntaxError as e:
            return [ReviewFinding("critical", "syntax", f"Syntax error: {e.msg}", line=e.lineno)]

    def _check_security(self, code: str) -> list[ReviewFinding]:
        """Check for common security issues."""
        findings: list[ReviewFinding] = []
        lines = code.splitlines()

        patterns = [
            (r"\beval\s*\(", "Use of eval() is a code injection risk", "Use ast.literal_eval() for safe parsing"),
            (r"\bexec\s*\(", "Use of exec() is a code injection risk", "Avoid exec(); use structured dispatch"),
            (r"\bos\.system\s*\(", "os.system() is vulnerable to shell injection", "Use subprocess.run() with shell=False"),
            (r"password\s*=\s*['\"]", "Hardcoded password detected", "Use environment variables or a secrets manager"),
            (r"\bpickle\.loads?\s*\(", "pickle.load() can execute arbitrary code", "Use json for untrusted data"),
        ]

        for i, line in enumerate(lines, 1):
            for pattern, message, suggestion in patterns:
                if re.search(pattern, line):
                    findings.append(ReviewFinding("critical", "security", message, line=i, suggestion=suggestion))

        return findings

    def _check_style(self, code: str) -> list[ReviewFinding]:
        """Check for style issues."""
        findings: list[ReviewFinding] = []

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return findings

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not ast.get_docstring(node):
                    findings.append(ReviewFinding(
                        "info", "style",
                        f"Function '{node.name}' missing docstring",
                        line=node.lineno,
                        suggestion="Add a Google-style docstring",
                    ))

                if not node.returns and node.name != "__init__":
                    findings.append(ReviewFinding(
                        "warning", "style",
                        f"Function '{node.name}' missing return type annotation",
                        line=node.lineno,
                        suggestion="Add -> ReturnType annotation",
                    ))

            if isinstance(node, ast.ClassDef):
                if not ast.get_docstring(node):
                    findings.append(ReviewFinding(
                        "info", "style",
                        f"Class '{node.name}' missing docstring",
                        line=node.lineno,
                    ))

        return findings

    def _check_complexity(self, code: str) -> list[ReviewFinding]:
        """Check for complexity issues."""
        findings: list[ReviewFinding] = []
        lines = code.splitlines()

        if len(lines) > 300:
            findings.append(ReviewFinding(
                "warning", "complexity",
                f"File has {len(lines)} lines (limit: 300)",
                suggestion="Split into smaller modules",
            ))

        try:
            tree = ast.parse(code)
        except SyntaxError:
            return findings

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                func_lines = (node.end_lineno or node.lineno) - node.lineno + 1
                if func_lines > 50:
                    findings.append(ReviewFinding(
                        "warning", "complexity",
                        f"Function '{node.name}' is {func_lines} lines long",
                        line=node.lineno,
                        suggestion="Extract helper functions",
                    ))

                nesting = self._max_nesting(node)
                if nesting > 4:
                    findings.append(ReviewFinding(
                        "warning", "complexity",
                        f"Function '{node.name}' has nesting depth {nesting}",
                        line=node.lineno,
                        suggestion="Use early returns or extract logic",
                    ))

        return findings

    def _max_nesting(self, node: ast.AST, depth: int = 0) -> int:
        """Calculate maximum nesting depth of a node."""
        max_depth = depth
        nesting_types = (ast.If, ast.For, ast.While, ast.With, ast.Try)
        for child in ast.iter_child_nodes(node):
            if isinstance(child, nesting_types):
                max_depth = max(max_depth, self._max_nesting(child, depth + 1))
            else:
                max_depth = max(max_depth, self._max_nesting(child, depth))
        return max_depth


if __name__ == "__main__":
    print("=== Reviewer Agent Demo ===\n")

    agent = ReviewerAgent(shared_memory=SharedMemory())

    sample_code = '''
import os

def process_data(items):
    password = "secret123"
    for item in items:
        result = eval(item)
    return result

class DataProcessor:
    def run(self):
        os.system("echo hello")
'''

    result = agent.run({"code": sample_code, "focus": "all"})
    report = result.output

    print(f"Review: {report['total_findings']} findings "
          f"({report['critical']} critical, {report['warnings']} warnings, {report['info']} info)")
    print(f"Approved: {report['approved']}\n")

    for finding in report["findings"]:
        icon = {"critical": "🔴", "warning": "🟡", "info": "🔵"}[finding["severity"]]
        line_info = f" (line {finding['line']})" if finding["line"] else ""
        print(f"  {icon} [{finding['category']}]{line_info} {finding['message']}")
        if finding["suggestion"]:
            print(f"     → {finding['suggestion']}")
