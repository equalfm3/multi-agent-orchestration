"""Base agent interface for all specialist agents.

Defines the abstract contract that every agent must implement, along
with common infrastructure for tool access, memory, messaging, and
execution tracing. Specialist agents inherit from BaseAgent and
override the process_task method.
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from src.communication.protocol import Message, MessageBus, MessageType
from src.logging.trace import ExecutionTrace, TraceEventType
from src.memory.shared_memory import SharedMemory
from src.tools.registry import ToolRegistry, ToolResult


class AgentStatus(Enum):
    """Lifecycle states for an agent."""

    IDLE = "idle"
    BUSY = "busy"
    WAITING = "waiting"
    ERROR = "error"
    STOPPED = "stopped"


@dataclass
class TaskResult:
    """Result returned by an agent after processing a task.

    Attributes:
        success: Whether the task completed successfully.
        output: The task's output data.
        artifacts: Files or objects produced.
        error: Error message if the task failed.
        duration_ms: Processing time in milliseconds.
        tool_calls: Number of tool invocations made.
    """

    success: bool
    output: Any = None
    artifacts: list[str] = field(default_factory=list)
    error: str | None = None
    duration_ms: float = 0.0
    tool_calls: int = 0


@dataclass
class AgentCapability:
    """Describes what an agent can do.

    Attributes:
        name: Capability name (e.g., 'code_generation').
        description: What this capability covers.
        confidence: Self-assessed confidence from 0 to 1.
    """

    name: str
    description: str
    confidence: float = 0.8


class BaseAgent(ABC):
    """Abstract base class for all agents in the orchestration system.

    Provides common infrastructure for tool use, shared memory access,
    message handling, and execution tracing. Subclasses implement
    process_task() with their specialist logic.
    """

    def __init__(
        self,
        agent_id: str,
        name: str,
        capabilities: list[AgentCapability] | None = None,
        tool_registry: ToolRegistry | None = None,
        shared_memory: SharedMemory | None = None,
        message_bus: MessageBus | None = None,
        trace: ExecutionTrace | None = None,
    ) -> None:
        self.agent_id = agent_id
        self.name = name
        self.capabilities = capabilities or []
        self.status = AgentStatus.IDLE
        self._tools = tool_registry
        self._memory = shared_memory
        self._bus = message_bus
        self._trace = trace
        self._inbox: list[Message] = []

        if self._bus:
            self._bus.subscribe(self.agent_id, self._on_message)

    def _on_message(self, message: Message) -> None:
        """Handle incoming messages from the bus.

        Args:
            message: The received message.
        """
        self._inbox.append(message)

    def use_tool(self, tool_name: str, **kwargs: Any) -> ToolResult:
        """Invoke a tool from the registry.

        Args:
            tool_name: Name of the tool to use.
            **kwargs: Tool arguments.

        Returns:
            ToolResult from the registry.

        Raises:
            RuntimeError: If no tool registry is configured.
        """
        if not self._tools:
            raise RuntimeError(f"Agent {self.agent_id} has no tool registry")

        if self._trace:
            self._trace.record(
                TraceEventType.TOOL_CALL, self.agent_id,
                {"tool": tool_name, "args": {k: str(v)[:100] for k, v in kwargs.items()}},
            )

        result = self._tools.execute(tool_name, self.agent_id, **kwargs)

        if self._trace:
            self._trace.record(
                TraceEventType.TOOL_RESULT, self.agent_id,
                {"tool": tool_name, "success": result.success, "duration_ms": result.duration_ms},
            )

        return result

    def read_memory(self, key: str, namespace: str = "global") -> Any | None:
        """Read from shared memory.

        Args:
            key: Memory key.
            namespace: Memory namespace.

        Returns:
            The stored value, or None.
        """
        if not self._memory:
            return None
        return self._memory.read(key, namespace)

    def write_memory(self, key: str, value: Any, namespace: str = "global") -> None:
        """Write to shared memory.

        Args:
            key: Memory key.
            value: Value to store.
            namespace: Memory namespace.
        """
        if self._memory:
            self._memory.write(key, value, namespace, agent_id=self.agent_id)
            if self._trace:
                self._trace.record(
                    TraceEventType.MEMORY_WRITE, self.agent_id,
                    {"key": key, "namespace": namespace},
                )

    def send_message(self, receiver: str, msg_type: MessageType, payload: dict[str, Any]) -> None:
        """Send a message to another agent.

        Args:
            receiver: Target agent ID.
            msg_type: Message type.
            payload: Message data.
        """
        if self._bus:
            msg = Message(sender=self.agent_id, receiver=receiver, msg_type=msg_type, payload=payload)
            self._bus.publish(msg)

    def run(self, task: dict[str, Any]) -> TaskResult:
        """Execute a task with status tracking and tracing.

        Wraps process_task() with status management, timing, and
        error handling.

        Args:
            task: Task specification dictionary.

        Returns:
            TaskResult with output or error.
        """
        self.status = AgentStatus.BUSY
        start = time.time()

        if self._trace:
            self._trace.record(
                TraceEventType.TASK_ASSIGNED, self.agent_id,
                {"task": task.get("description", "unknown")},
            )

        try:
            result = self.process_task(task)
            result.duration_ms = (time.time() - start) * 1000
            self.status = AgentStatus.IDLE

            if self._trace:
                evt_type = TraceEventType.TASK_COMPLETED if result.success else TraceEventType.TASK_FAILED
                self._trace.record(evt_type, self.agent_id, {"success": result.success, "duration_ms": result.duration_ms})

            return result
        except Exception as exc:
            self.status = AgentStatus.ERROR
            duration = (time.time() - start) * 1000
            if self._trace:
                self._trace.record(TraceEventType.ERROR, self.agent_id, {"error": str(exc)})
            return TaskResult(success=False, error=str(exc), duration_ms=duration)

    @abstractmethod
    def process_task(self, task: dict[str, Any]) -> TaskResult:
        """Process a task. Implemented by specialist agents.

        Args:
            task: Task specification with at least a 'description' key.

        Returns:
            TaskResult with the agent's output.
        """
        ...

    def describe(self) -> dict[str, Any]:
        """Describe this agent's identity and capabilities.

        Returns:
            Dictionary with agent metadata.
        """
        return {
            "agent_id": self.agent_id,
            "name": self.name,
            "status": self.status.value,
            "capabilities": [{"name": c.name, "confidence": c.confidence} for c in self.capabilities],
        }


if __name__ == "__main__":
    class EchoAgent(BaseAgent):
        """Simple agent that echoes its task for testing."""

        def process_task(self, task: dict[str, Any]) -> TaskResult:
            return TaskResult(success=True, output=f"Echo: {task.get('description', '?')}")

    print("=== Base Agent Demo ===\n")

    memory = SharedMemory()
    bus = MessageBus()
    trace = ExecutionTrace()

    agent = EchoAgent(
        agent_id="echo-1",
        name="Echo Agent",
        capabilities=[AgentCapability("echo", "Echoes input back")],
        shared_memory=memory,
        message_bus=bus,
        trace=trace,
    )

    print(f"Agent: {agent.describe()}")

    result = agent.run({"description": "Hello, multi-agent world!"})
    print(f"Result: {result.output} (took {result.duration_ms:.1f}ms)")

    agent.write_memory("greeting", "Hello from echo agent")
    print(f"Memory: {agent.read_memory('greeting')}")

    print(f"Trace events: {trace.event_count}")
