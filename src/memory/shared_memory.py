"""Shared memory for cross-agent state.

Provides a thread-safe key-value store with namespacing, versioning,
and change notifications. Agents read and write to shared memory to
coordinate without direct message passing.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class MemoryEntry:
    """A single entry in shared memory.

    Attributes:
        key: The entry key.
        value: Stored data.
        namespace: Logical grouping (e.g., agent ID or 'global').
        version: Auto-incremented on each update.
        updated_by: ID of the agent that last wrote this entry.
        updated_at: Unix timestamp of last write.
    """

    key: str
    value: Any
    namespace: str = "global"
    version: int = 1
    updated_by: str = "system"
    updated_at: float = field(default_factory=time.time)


class SharedMemory:
    """Thread-safe shared state store for multi-agent coordination.

    Supports namespaced keys, version tracking, and watchers that fire
    when specific keys change. Designed for a single-process multi-agent
    system where agents run as coroutines or threads.
    """

    def __init__(self) -> None:
        self._store: dict[str, MemoryEntry] = {}
        self._lock = threading.RLock()
        self._watchers: dict[str, list[Callable[[MemoryEntry], None]]] = {}

    def _full_key(self, namespace: str, key: str) -> str:
        """Build a namespaced key.

        Args:
            namespace: The namespace prefix.
            key: The entry key.

        Returns:
            Combined key string.
        """
        return f"{namespace}:{key}"

    def write(self, key: str, value: Any, namespace: str = "global", agent_id: str = "system") -> MemoryEntry:
        """Write a value to shared memory.

        Creates a new entry or updates an existing one, incrementing
        the version counter. Notifies any registered watchers.

        Args:
            key: The entry key.
            value: Data to store.
            namespace: Logical grouping.
            agent_id: ID of the writing agent.

        Returns:
            The created or updated MemoryEntry.
        """
        fk = self._full_key(namespace, key)
        with self._lock:
            existing = self._store.get(fk)
            version = (existing.version + 1) if existing else 1
            entry = MemoryEntry(
                key=key,
                value=value,
                namespace=namespace,
                version=version,
                updated_by=agent_id,
                updated_at=time.time(),
            )
            self._store[fk] = entry

        for watcher in self._watchers.get(fk, []):
            watcher(entry)

        return entry

    def read(self, key: str, namespace: str = "global") -> Any | None:
        """Read a value from shared memory.

        Args:
            key: The entry key.
            namespace: Logical grouping.

        Returns:
            The stored value, or None if not found.
        """
        fk = self._full_key(namespace, key)
        with self._lock:
            entry = self._store.get(fk)
            return entry.value if entry else None

    def read_entry(self, key: str, namespace: str = "global") -> MemoryEntry | None:
        """Read the full entry metadata from shared memory.

        Args:
            key: The entry key.
            namespace: Logical grouping.

        Returns:
            The MemoryEntry, or None if not found.
        """
        fk = self._full_key(namespace, key)
        with self._lock:
            return self._store.get(fk)

    def delete(self, key: str, namespace: str = "global") -> bool:
        """Remove an entry from shared memory.

        Args:
            key: The entry key.
            namespace: Logical grouping.

        Returns:
            True if the entry existed and was removed.
        """
        fk = self._full_key(namespace, key)
        with self._lock:
            return self._store.pop(fk, None) is not None

    def list_keys(self, namespace: str | None = None) -> list[str]:
        """List all keys, optionally filtered by namespace.

        Args:
            namespace: If provided, only return keys in this namespace.

        Returns:
            List of full keys (namespace:key format).
        """
        with self._lock:
            if namespace:
                return [k for k in self._store if k.startswith(f"{namespace}:")]
            return list(self._store.keys())

    def watch(self, key: str, callback: Callable[[MemoryEntry], None], namespace: str = "global") -> None:
        """Register a watcher for changes to a key.

        Args:
            key: The entry key to watch.
            callback: Function called with the new entry on change.
            namespace: Logical grouping.
        """
        fk = self._full_key(namespace, key)
        self._watchers.setdefault(fk, []).append(callback)

    def snapshot(self, namespace: str | None = None) -> dict[str, Any]:
        """Take a snapshot of current memory state.

        Args:
            namespace: If provided, only snapshot this namespace.

        Returns:
            Dictionary mapping keys to their current values.
        """
        with self._lock:
            items = self._store.items()
            if namespace:
                items = [(k, v) for k, v in items if k.startswith(f"{namespace}:")]
            return {k: v.value for k, v in items}


if __name__ == "__main__":
    mem = SharedMemory()

    print("=== Shared Memory Demo ===\n")

    changes: list[str] = []
    mem.watch("plan", lambda e: changes.append(f"v{e.version} by {e.updated_by}"))

    mem.write("plan", {"steps": ["research", "implement"]}, agent_id="planner")
    mem.write("plan", {"steps": ["research", "implement", "review"]}, agent_id="planner")

    print(f"Current plan: {mem.read('plan')}")
    entry = mem.read_entry("plan")
    print(f"Version: {entry.version}, Updated by: {entry.updated_by}")
    print(f"Change notifications: {changes}")

    mem.write("findings", ["paper_a", "paper_b"], namespace="researcher", agent_id="researcher")
    mem.write("code", "def hello(): pass", namespace="coder", agent_id="coder")

    print(f"\nAll keys: {mem.list_keys()}")
    print(f"Researcher keys: {mem.list_keys('researcher')}")
    print(f"Global snapshot: {mem.snapshot('global')}")
