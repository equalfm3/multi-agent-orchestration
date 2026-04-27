"""Persistent knowledge store for agent learning.

Stores facts, documents, and embeddings that persist across tasks.
Agents contribute knowledge during execution and query it for context
in future tasks. Supports tagging, relevance scoring, and expiration.
"""

from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class KnowledgeItem:
    """A single piece of knowledge in the store.

    Attributes:
        content: The knowledge content (text, dict, etc.).
        source: Which agent or tool produced this knowledge.
        tags: Categorical labels for retrieval.
        metadata: Additional structured data.
        item_id: Unique identifier.
        created_at: Unix timestamp of creation.
        relevance_score: How useful this item has been (updated on access).
        access_count: Number of times this item was retrieved.
        expires_at: Optional expiration timestamp.
    """

    content: Any
    source: str
    tags: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    item_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    created_at: float = field(default_factory=time.time)
    relevance_score: float = 1.0
    access_count: int = 0
    expires_at: float | None = None

    @property
    def is_expired(self) -> bool:
        """Check if this item has passed its expiration time."""
        if self.expires_at is None:
            return False
        return time.time() > self.expires_at


class KnowledgeBase:
    """Persistent knowledge store with tagging and relevance scoring.

    Agents add knowledge items during task execution. Items are tagged
    for categorical retrieval and scored by relevance (a combination of
    recency and access frequency). Expired items are pruned on query.
    """

    def __init__(self) -> None:
        self._items: dict[str, KnowledgeItem] = {}

    def add(
        self,
        content: Any,
        source: str,
        tags: list[str] | None = None,
        metadata: dict[str, Any] | None = None,
        ttl_seconds: float | None = None,
    ) -> KnowledgeItem:
        """Add a knowledge item to the store.

        Args:
            content: The knowledge content.
            source: Agent or tool that produced it.
            tags: Categorical labels.
            metadata: Additional structured data.
            ttl_seconds: Time-to-live in seconds; None means no expiration.

        Returns:
            The created KnowledgeItem.
        """
        expires_at = (time.time() + ttl_seconds) if ttl_seconds else None
        item = KnowledgeItem(
            content=content,
            source=source,
            tags=tags or [],
            metadata=metadata or {},
            expires_at=expires_at,
        )
        self._items[item.item_id] = item
        return item

    def get(self, item_id: str) -> KnowledgeItem | None:
        """Retrieve a specific item by ID.

        Args:
            item_id: The unique identifier.

        Returns:
            The KnowledgeItem, or None if not found or expired.
        """
        item = self._items.get(item_id)
        if item and item.is_expired:
            del self._items[item_id]
            return None
        if item:
            item.access_count += 1
        return item

    def query(
        self,
        tags: list[str] | None = None,
        source: str | None = None,
        min_relevance: float = 0.0,
        limit: int = 10,
    ) -> list[KnowledgeItem]:
        """Query knowledge items with filters.

        Prunes expired items, then filters by tags, source, and minimum
        relevance score. Results are sorted by relevance descending.

        Args:
            tags: Required tags (all must match).
            source: Filter by source agent.
            min_relevance: Minimum relevance score threshold.
            limit: Maximum number of results.

        Returns:
            Sorted list of matching KnowledgeItems.
        """
        self._prune_expired()

        results = list(self._items.values())

        if tags:
            tag_set = set(tags)
            results = [item for item in results if tag_set.issubset(set(item.tags))]

        if source:
            results = [item for item in results if item.source == source]

        results = [item for item in results if item.relevance_score >= min_relevance]

        results.sort(key=lambda x: x.relevance_score, reverse=True)

        for item in results[:limit]:
            item.access_count += 1

        return results[:limit]

    def update_relevance(self, item_id: str, delta: float) -> float | None:
        """Adjust the relevance score of an item.

        Args:
            item_id: The item to update.
            delta: Amount to add to the relevance score.

        Returns:
            The new relevance score, or None if item not found.
        """
        item = self._items.get(item_id)
        if item:
            item.relevance_score = max(0.0, item.relevance_score + delta)
            return item.relevance_score
        return None

    def remove(self, item_id: str) -> bool:
        """Remove an item from the knowledge base.

        Args:
            item_id: The item to remove.

        Returns:
            True if the item existed and was removed.
        """
        return self._items.pop(item_id, None) is not None

    def _prune_expired(self) -> int:
        """Remove all expired items.

        Returns:
            Number of items pruned.
        """
        expired = [k for k, v in self._items.items() if v.is_expired]
        for k in expired:
            del self._items[k]
        return len(expired)

    @property
    def size(self) -> int:
        """Number of items currently in the knowledge base."""
        return len(self._items)

    def summary(self) -> dict[str, Any]:
        """Get a summary of the knowledge base state.

        Returns:
            Dictionary with counts by source and tag distribution.
        """
        by_source: dict[str, int] = {}
        by_tag: dict[str, int] = {}
        for item in self._items.values():
            by_source[item.source] = by_source.get(item.source, 0) + 1
            for tag in item.tags:
                by_tag[tag] = by_tag.get(tag, 0) + 1
        return {"total": self.size, "by_source": by_source, "by_tag": by_tag}


if __name__ == "__main__":
    kb = KnowledgeBase()

    print("=== Knowledge Base Demo ===\n")

    kb.add("Flask uses Werkzeug WSGI toolkit", source="researcher", tags=["flask", "python", "web"])
    kb.add("Use bcrypt for password hashing", source="reviewer", tags=["security", "python"])
    kb.add("SQLAlchemy ORM pattern for models", source="coder", tags=["python", "database"])
    kb.add("Temporary build note", source="coder", tags=["temp"], ttl_seconds=0.001)

    import time as _t
    _t.sleep(0.01)

    python_items = kb.query(tags=["python"])
    print(f"Python knowledge ({len(python_items)} items):")
    for item in python_items:
        print(f"  [{item.source}] {item.content}")

    security = kb.query(tags=["security"])
    print(f"\nSecurity knowledge: {[i.content for i in security]}")

    print(f"\nKB summary: {kb.summary()}")
