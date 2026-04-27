"""Inter-agent messaging protocol.

Defines the message types, routing, and communication channels that agents
use to exchange information. Messages are typed, timestamped, and carry
metadata for tracing through the execution pipeline.
"""

from __future__ import annotations

import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable


class MessageType(Enum):
    """Types of messages exchanged between agents."""

    TASK_REQUEST = "task_request"
    TASK_RESULT = "task_result"
    STATUS_UPDATE = "status_update"
    KNOWLEDGE_SHARE = "knowledge_share"
    APPROVAL_REQUEST = "approval_request"
    APPROVAL_RESPONSE = "approval_response"
    ERROR = "error"
    HEARTBEAT = "heartbeat"


class Priority(Enum):
    """Message priority levels."""

    LOW = 0
    NORMAL = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class Message:
    """A single message in the inter-agent protocol.

    Attributes:
        sender: ID of the sending agent.
        receiver: ID of the receiving agent, or 'broadcast'.
        msg_type: Category of the message.
        payload: Arbitrary data carried by the message.
        priority: Delivery priority.
        message_id: Unique identifier for this message.
        parent_id: ID of the message this is replying to, if any.
        timestamp: Unix timestamp of creation.
    """

    sender: str
    receiver: str
    msg_type: MessageType
    payload: dict[str, Any]
    priority: Priority = Priority.NORMAL
    message_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    parent_id: str | None = None
    timestamp: float = field(default_factory=time.time)

    def reply(self, payload: dict[str, Any], msg_type: MessageType | None = None) -> Message:
        """Create a reply to this message.

        Args:
            payload: Data for the reply.
            msg_type: Override message type; defaults to TASK_RESULT.

        Returns:
            A new Message addressed to the original sender.
        """
        return Message(
            sender=self.receiver,
            receiver=self.sender,
            msg_type=msg_type or MessageType.TASK_RESULT,
            payload=payload,
            parent_id=self.message_id,
        )


class MessageBus:
    """Central message bus for agent communication.

    Agents subscribe to topics (their own ID or 'broadcast') and receive
    messages through registered handlers. Supports synchronous dispatch
    with priority ordering.
    """

    def __init__(self) -> None:
        self._subscribers: dict[str, list[Callable[[Message], None]]] = defaultdict(list)
        self._history: list[Message] = []
        self._pending: dict[str, list[Message]] = defaultdict(list)

    def subscribe(self, topic: str, handler: Callable[[Message], None]) -> None:
        """Register a handler for messages on a topic.

        Args:
            topic: The topic to subscribe to (usually agent ID).
            handler: Callback invoked when a message arrives.
        """
        self._subscribers[topic].append(handler)

    def unsubscribe(self, topic: str, handler: Callable[[Message], None]) -> None:
        """Remove a handler from a topic.

        Args:
            topic: The topic to unsubscribe from.
            handler: The callback to remove.
        """
        if handler in self._subscribers[topic]:
            self._subscribers[topic].remove(handler)

    def publish(self, message: Message) -> None:
        """Send a message to its receiver.

        Dispatches to all handlers subscribed to the receiver topic,
        plus any broadcast subscribers. Messages are logged to history.

        Args:
            message: The message to deliver.
        """
        self._history.append(message)

        targets = set()
        for handler in self._subscribers.get(message.receiver, []):
            targets.add(id(handler))
            handler(message)

        if message.receiver != "broadcast":
            for handler in self._subscribers.get("broadcast", []):
                if id(handler) not in targets:
                    handler(message)

        if not self._subscribers.get(message.receiver):
            self._pending[message.receiver].append(message)

    def drain_pending(self, topic: str) -> list[Message]:
        """Retrieve and clear pending messages for a topic.

        Args:
            topic: The topic to drain.

        Returns:
            List of messages that were waiting for delivery.
        """
        messages = sorted(
            self._pending.pop(topic, []),
            key=lambda m: m.priority.value,
            reverse=True,
        )
        return messages

    def get_history(self, sender: str | None = None, receiver: str | None = None) -> list[Message]:
        """Query message history with optional filters.

        Args:
            sender: Filter by sender ID.
            receiver: Filter by receiver ID.

        Returns:
            Filtered list of historical messages.
        """
        result = self._history
        if sender:
            result = [m for m in result if m.sender == sender]
        if receiver:
            result = [m for m in result if m.receiver == receiver]
        return result

    @property
    def message_count(self) -> int:
        """Total number of messages sent through the bus."""
        return len(self._history)


if __name__ == "__main__":
    bus = MessageBus()
    received: list[Message] = []

    def on_message(msg: Message) -> None:
        received.append(msg)
        print(f"  [{msg.receiver}] got {msg.msg_type.value} from {msg.sender}: {msg.payload}")

    bus.subscribe("planner", on_message)
    bus.subscribe("coder", on_message)
    bus.subscribe("broadcast", on_message)

    print("=== Inter-Agent Communication Demo ===\n")

    task_msg = Message(
        sender="planner",
        receiver="coder",
        msg_type=MessageType.TASK_REQUEST,
        payload={"task": "Implement login endpoint", "language": "python"},
        priority=Priority.HIGH,
    )
    print(f"Planner sends task to Coder:")
    bus.publish(task_msg)

    reply = task_msg.reply({"status": "complete", "files": ["auth.py"]})
    print(f"\nCoder replies:")
    bus.publish(reply)

    broadcast = Message(
        sender="monitor",
        receiver="broadcast",
        msg_type=MessageType.STATUS_UPDATE,
        payload={"phase": "implementation", "progress": 0.5},
    )
    print(f"\nMonitor broadcasts status:")
    bus.publish(broadcast)

    print(f"\nTotal messages: {bus.message_count}")
    print(f"Messages to planner: {len(bus.get_history(receiver='planner'))}")
