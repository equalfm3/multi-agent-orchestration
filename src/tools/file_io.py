"""File I/O tool for agents.

Provides controlled file read/write operations within a sandboxed
workspace directory. Agents cannot access files outside the workspace,
and all operations are logged for audit.
"""

from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from src.tools.registry import ToolParameter, ToolRegistry, ToolSchema


@dataclass
class FileOperation:
    """Record of a file operation.

    Attributes:
        operation: Type of operation (read, write, list, delete).
        path: File path relative to workspace.
        agent_id: Agent that performed the operation.
        success: Whether the operation succeeded.
        timestamp: When the operation occurred.
        details: Additional information about the operation.
    """

    operation: str
    path: str
    agent_id: str
    success: bool
    timestamp: float = field(default_factory=time.time)
    details: str = ""


class FileIOTool:
    """Sandboxed file operations for agents.

    All paths are resolved relative to a workspace root directory.
    Path traversal attacks are blocked by validating resolved paths
    stay within the workspace.
    """

    TOOL_NAME = "file_io"

    def __init__(self, workspace_root: str | Path) -> None:
        self._root = Path(workspace_root).resolve()
        self._root.mkdir(parents=True, exist_ok=True)
        self._audit_log: list[FileOperation] = []

    def _resolve_safe(self, path: str) -> Path:
        """Resolve a path safely within the workspace.

        Args:
            path: Relative path within the workspace.

        Returns:
            Resolved absolute path.

        Raises:
            PermissionError: If the path escapes the workspace.
        """
        resolved = (self._root / path).resolve()
        if not str(resolved).startswith(str(self._root)):
            raise PermissionError(f"Path escapes workspace: {path}")
        return resolved

    def _log(self, op: str, path: str, agent_id: str, success: bool, details: str = "") -> None:
        """Record a file operation in the audit log."""
        self._audit_log.append(FileOperation(
            operation=op, path=path, agent_id=agent_id,
            success=success, details=details,
        ))

    def read_file(self, path: str, agent_id: str = "system") -> str:
        """Read a file from the workspace.

        Args:
            path: Relative path to the file.
            agent_id: ID of the requesting agent.

        Returns:
            File contents as a string.

        Raises:
            FileNotFoundError: If the file doesn't exist.
            PermissionError: If the path escapes the workspace.
        """
        try:
            resolved = self._resolve_safe(path)
            content = resolved.read_text(encoding="utf-8")
            self._log("read", path, agent_id, True, f"{len(content)} chars")
            return content
        except Exception as exc:
            self._log("read", path, agent_id, False, str(exc))
            raise

    def write_file(self, path: str, content: str, agent_id: str = "system") -> int:
        """Write content to a file in the workspace.

        Creates parent directories as needed.

        Args:
            path: Relative path to the file.
            content: Content to write.
            agent_id: ID of the requesting agent.

        Returns:
            Number of characters written.

        Raises:
            PermissionError: If the path escapes the workspace.
        """
        try:
            resolved = self._resolve_safe(path)
            resolved.parent.mkdir(parents=True, exist_ok=True)
            resolved.write_text(content, encoding="utf-8")
            self._log("write", path, agent_id, True, f"{len(content)} chars")
            return len(content)
        except Exception as exc:
            self._log("write", path, agent_id, False, str(exc))
            raise

    def list_directory(self, path: str = ".", agent_id: str = "system") -> list[dict[str, Any]]:
        """List contents of a directory in the workspace.

        Args:
            path: Relative path to the directory.
            agent_id: ID of the requesting agent.

        Returns:
            List of dicts with 'name', 'type', and 'size' keys.

        Raises:
            FileNotFoundError: If the directory doesn't exist.
        """
        try:
            resolved = self._resolve_safe(path)
            if not resolved.is_dir():
                raise FileNotFoundError(f"Not a directory: {path}")

            entries = []
            for item in sorted(resolved.iterdir()):
                entry = {
                    "name": item.name,
                    "type": "directory" if item.is_dir() else "file",
                    "size": item.stat().st_size if item.is_file() else 0,
                }
                entries.append(entry)

            self._log("list", path, agent_id, True, f"{len(entries)} entries")
            return entries
        except Exception as exc:
            self._log("list", path, agent_id, False, str(exc))
            raise

    def delete_file(self, path: str, agent_id: str = "system") -> bool:
        """Delete a file from the workspace.

        Args:
            path: Relative path to the file.
            agent_id: ID of the requesting agent.

        Returns:
            True if the file was deleted.

        Raises:
            PermissionError: If the path escapes the workspace.
        """
        try:
            resolved = self._resolve_safe(path)
            if resolved.is_file():
                resolved.unlink()
                self._log("delete", path, agent_id, True)
                return True
            self._log("delete", path, agent_id, False, "Not a file")
            return False
        except Exception as exc:
            self._log("delete", path, agent_id, False, str(exc))
            raise

    def register(self, registry: ToolRegistry) -> None:
        """Register file I/O tools with a ToolRegistry.

        Args:
            registry: The registry to register with.
        """
        read_schema = ToolSchema(
            name="file_read",
            description="Read a file from the workspace",
            parameters=[ToolParameter("path", "str", "File path", required=True)],
            returns="str",
        )
        registry.register(read_schema, lambda path: self.read_file(path))

        write_schema = ToolSchema(
            name="file_write",
            description="Write content to a file",
            parameters=[
                ToolParameter("path", "str", "File path", required=True),
                ToolParameter("content", "str", "Content to write", required=True),
            ],
            returns="int",
        )
        registry.register(write_schema, lambda path, content: self.write_file(path, content))

    @property
    def audit_log(self) -> list[FileOperation]:
        """Full audit log of file operations."""
        return list(self._audit_log)


if __name__ == "__main__":
    import tempfile

    print("=== File I/O Tool Demo ===\n")

    with tempfile.TemporaryDirectory() as tmpdir:
        tool = FileIOTool(tmpdir)

        tool.write_file("src/main.py", "def hello():\n    return 'world'\n", agent_id="coder")
        tool.write_file("docs/README.md", "# Project\nA demo project.\n", agent_id="coder")

        content = tool.read_file("src/main.py", agent_id="reviewer")
        print(f"Read src/main.py:\n{content}")

        entries = tool.list_directory(".", agent_id="planner")
        print(f"Workspace contents: {[e['name'] for e in entries]}")

        entries = tool.list_directory("src", agent_id="planner")
        print(f"src/ contents: {entries}")

        try:
            tool.read_file("../../etc/passwd", agent_id="attacker")
        except PermissionError as e:
            print(f"\nPath traversal blocked: {e}")

        print(f"\nAudit log ({len(tool.audit_log)} operations):")
        for op in tool.audit_log:
            print(f"  {op.operation:6s} {op.path:20s} by {op.agent_id:10s} {'OK' if op.success else 'FAIL'}")
