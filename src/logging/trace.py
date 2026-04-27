"""Execution trace logging and replay.

Records every action taken during multi-agent execution: task assignments,
tool calls, messages, memory writes, and agent decisions. Traces can be
serialized for debugging, auditing, and replay.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class TraceEventType(Enum):
    """Types of events recorded in an execution trace."""

    TASK_CREATED = "task_created"
    TASK_ASSIGNED = "task_assigned"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TOOL_CALL = "tool_call"
    TOOL_RESULT = "tool_result"
    MESSAGE_SENT = "message_sent"
    MEMORY_WRITE = "memory_write"
    MEMORY_READ = "memory_read"
    AGENT_DECISION = "agent_decision"
    APPROVAL_REQUESTED = "approval_requested"
    APPROVAL_GRANTED = "approval_granted"
    APPROVAL_DENIED = "approval_denied"
    ERROR = "error"


@dataclass
class TraceEvent:
    """A single event in the execution trace.

    Attributes:
        event_type: Category of the event.
        agent_id: Agent involved in the event.
        data: Event-specific payload.
        timestamp: When the event occurred.
        trace_id: ID of the parent trace.
        parent_event_id: ID of the causally preceding event.
        event_id: Unique identifier for this event.
    """

    event_type: TraceEventType
    agent_id: str
    data: dict[str, Any]
    timestamp: float = field(default_factory=time.time)
    trace_id: str = ""
    parent_event_id: str | None = None
    event_id: str = field(default_factory=lambda: f"evt-{int(time.time() * 1000) % 100000}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize the event to a dictionary.

        Returns:
            Dictionary representation with enum values as strings.
        """
        d = asdict(self)
        d["event_type"] = self.event_type.value
        return d


class ExecutionTrace:
    """Records and manages a full execution trace.

    Collects events from all agents during a task execution, provides
    filtering and querying, and supports serialization for replay.
    """

    def __init__(self, trace_id: str = "") -> None:
        self.trace_id = trace_id or f"trace-{int(time.time())}"
        self._events: list[TraceEvent] = []
        self._start_time = time.time()

    def record(
        self,
        event_type: TraceEventType,
        agent_id: str,
        data: dict[str, Any],
        parent_event_id: str | None = None,
    ) -> TraceEvent:
        """Record a new event in the trace.

        Args:
            event_type: Category of the event.
            agent_id: Agent involved.
            data: Event payload.
            parent_event_id: Causal parent event.

        Returns:
            The recorded TraceEvent.
        """
        event = TraceEvent(
            event_type=event_type,
            agent_id=agent_id,
            data=data,
            trace_id=self.trace_id,
            parent_event_id=parent_event_id,
        )
        self._events.append(event)
        return event

    def get_events(
        self,
        agent_id: str | None = None,
        event_type: TraceEventType | None = None,
    ) -> list[TraceEvent]:
        """Query events with optional filters.

        Args:
            agent_id: Filter by agent.
            event_type: Filter by event type.

        Returns:
            Filtered list of events in chronological order.
        """
        result = self._events
        if agent_id:
            result = [e for e in result if e.agent_id == agent_id]
        if event_type:
            result = [e for e in result if e.event_type == event_type]
        return result

    def get_timeline(self) -> list[dict[str, Any]]:
        """Get a simplified timeline of all events.

        Returns:
            List of dicts with relative timestamps and summaries.
        """
        return [
            {
                "t": round(e.timestamp - self._start_time, 3),
                "agent": e.agent_id,
                "type": e.event_type.value,
                "summary": _summarize(e.data),
            }
            for e in self._events
        ]

    def to_json(self, indent: int = 2) -> str:
        """Serialize the full trace to JSON.

        Args:
            indent: JSON indentation level.

        Returns:
            JSON string of the trace.
        """
        return json.dumps(
            {
                "trace_id": self.trace_id,
                "event_count": len(self._events),
                "duration_s": round(time.time() - self._start_time, 3),
                "events": [e.to_dict() for e in self._events],
            },
            indent=indent,
            default=str,
        )

    @classmethod
    def from_json(cls, json_str: str) -> ExecutionTrace:
        """Deserialize a trace from JSON.

        Args:
            json_str: JSON string produced by to_json().

        Returns:
            Reconstructed ExecutionTrace.
        """
        data = json.loads(json_str)
        trace = cls(trace_id=data["trace_id"])
        for evt in data["events"]:
            event = TraceEvent(
                event_type=TraceEventType(evt["event_type"]),
                agent_id=evt["agent_id"],
                data=evt["data"],
                timestamp=evt["timestamp"],
                trace_id=evt["trace_id"],
                parent_event_id=evt.get("parent_event_id"),
                event_id=evt["event_id"],
            )
            trace._events.append(event)
        return trace

    @property
    def event_count(self) -> int:
        """Total number of events in the trace."""
        return len(self._events)

    def summary(self) -> dict[str, Any]:
        """Get a summary of the trace.

        Returns:
            Dictionary with counts by event type and agent.
        """
        by_type: dict[str, int] = {}
        by_agent: dict[str, int] = {}
        for e in self._events:
            by_type[e.event_type.value] = by_type.get(e.event_type.value, 0) + 1
            by_agent[e.agent_id] = by_agent.get(e.agent_id, 0) + 1
        return {
            "trace_id": self.trace_id,
            "total_events": self.event_count,
            "by_type": by_type,
            "by_agent": by_agent,
        }


def _summarize(data: dict[str, Any], max_len: int = 60) -> str:
    """Create a short summary string from event data.

    Args:
        data: Event payload.
        max_len: Maximum summary length.

    Returns:
        Truncated string summary.
    """
    text = str(data)
    if len(text) > max_len:
        return text[:max_len - 3] + "..."
    return text


if __name__ == "__main__":
    print("=== Execution Trace Demo ===\n")

    trace = ExecutionTrace(trace_id="demo-trace")

    e1 = trace.record(TraceEventType.TASK_CREATED, "planner", {"task": "Build auth module", "subtasks": 3})
    trace.record(TraceEventType.TASK_ASSIGNED, "planner", {"task": "Research auth patterns", "assignee": "researcher"}, parent_event_id=e1.event_id)
    trace.record(TraceEventType.TOOL_CALL, "researcher", {"tool": "web_search", "query": "Flask auth best practices"})
    trace.record(TraceEventType.TOOL_RESULT, "researcher", {"tool": "web_search", "results": 3})
    trace.record(TraceEventType.TASK_COMPLETED, "researcher", {"task": "Research auth patterns", "findings": 2})
    trace.record(TraceEventType.TASK_ASSIGNED, "planner", {"task": "Implement login", "assignee": "coder"})
    trace.record(TraceEventType.TOOL_CALL, "coder", {"tool": "code_exec", "code": "def login(): ..."})
    trace.record(TraceEventType.TASK_COMPLETED, "coder", {"task": "Implement login", "files": ["auth.py"]})

    print("Timeline:")
    for entry in trace.get_timeline():
        print(f"  [{entry['t']:6.3f}s] {entry['agent']:12s} {entry['type']:20s} {entry['summary']}")

    print(f"\nSummary: {trace.summary()}")

    json_str = trace.to_json()
    restored = ExecutionTrace.from_json(json_str)
    print(f"\nSerialized and restored: {restored.event_count} events")
