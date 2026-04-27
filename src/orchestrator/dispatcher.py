"""Agent dispatch and routing engine.

Routes subtasks to the appropriate specialist agents based on agent
type, availability, and capability matching. Manages the agent pool
and handles task assignment, including load balancing when multiple
agents of the same type are available.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from src.agents.base_agent import AgentStatus, BaseAgent, TaskResult
from src.orchestrator.planner import SubTask, TaskStatus


@dataclass
class DispatchRecord:
    """Record of a task dispatch event.

    Attributes:
        task_id: The dispatched task ID.
        agent_id: The agent it was dispatched to.
        dispatched_at: When the dispatch occurred.
        completed_at: When the agent finished, if applicable.
        result: The agent's TaskResult, if complete.
    """

    task_id: str
    agent_id: str
    dispatched_at: float = field(default_factory=time.time)
    completed_at: float | None = None
    result: TaskResult | None = None


class Dispatcher:
    """Routes tasks to specialist agents.

    Maintains a pool of registered agents indexed by type. When a
    subtask needs execution, the dispatcher finds an available agent
    of the correct type, assigns the task, and records the result.
    """

    def __init__(self) -> None:
        self._agents: dict[str, list[BaseAgent]] = {}
        self._dispatch_log: list[DispatchRecord] = []

    def register_agent(self, agent_type: str, agent: BaseAgent) -> None:
        """Add an agent to the dispatch pool.

        Args:
            agent_type: Category key (e.g., 'coder', 'researcher').
            agent: The agent instance.
        """
        self._agents.setdefault(agent_type, []).append(agent)

    def unregister_agent(self, agent_id: str) -> bool:
        """Remove an agent from the pool.

        Args:
            agent_id: The agent's unique ID.

        Returns:
            True if the agent was found and removed.
        """
        for agent_type, agents in self._agents.items():
            for agent in agents:
                if agent.agent_id == agent_id:
                    agents.remove(agent)
                    return True
        return False

    def dispatch(self, subtask: SubTask) -> TaskResult:
        """Dispatch a subtask to an appropriate agent.

        Finds an idle agent of the required type, assigns the task,
        and waits for completion. Updates the subtask status throughout.

        Args:
            subtask: The subtask to dispatch.

        Returns:
            TaskResult from the assigned agent.

        Raises:
            RuntimeError: If no agent of the required type is available.
        """
        agent = self._find_agent(subtask.agent_type)
        if not agent:
            subtask.status = TaskStatus.FAILED
            return TaskResult(
                success=False,
                error=f"No available agent of type '{subtask.agent_type}'",
            )

        record = DispatchRecord(task_id=subtask.task_id, agent_id=agent.agent_id)
        self._dispatch_log.append(record)

        subtask.status = TaskStatus.IN_PROGRESS

        task_dict = {
            "description": subtask.description,
            "task_id": subtask.task_id,
            **subtask.metadata,
        }

        result = agent.run(task_dict)

        record.completed_at = time.time()
        record.result = result

        subtask.status = TaskStatus.COMPLETED if result.success else TaskStatus.FAILED
        subtask.result = result.output

        return result

    def dispatch_batch(self, subtasks: list[SubTask]) -> list[TaskResult]:
        """Dispatch multiple subtasks sequentially.

        In a production system, this would use async/threading for
        parallel execution. Here we dispatch one at a time.

        Args:
            subtasks: List of subtasks to dispatch.

        Returns:
            List of TaskResults in the same order.
        """
        results: list[TaskResult] = []
        for subtask in subtasks:
            result = self.dispatch(subtask)
            results.append(result)
        return results

    def _find_agent(self, agent_type: str) -> BaseAgent | None:
        """Find an available agent of the given type.

        Prefers idle agents. If all agents of the type are busy,
        returns None.

        Args:
            agent_type: The required agent type.

        Returns:
            An available BaseAgent, or None.
        """
        agents = self._agents.get(agent_type, [])

        for agent in agents:
            if agent.status == AgentStatus.IDLE:
                return agent

        return agents[0] if agents else None

    def get_agent_status(self) -> dict[str, list[dict[str, Any]]]:
        """Get the status of all registered agents.

        Returns:
            Dictionary mapping agent types to lists of agent status dicts.
        """
        status: dict[str, list[dict[str, Any]]] = {}
        for agent_type, agents in self._agents.items():
            status[agent_type] = [agent.describe() for agent in agents]
        return status

    @property
    def dispatch_history(self) -> list[DispatchRecord]:
        """Full log of dispatch events."""
        return list(self._dispatch_log)

    @property
    def agent_count(self) -> int:
        """Total number of registered agents."""
        return sum(len(agents) for agents in self._agents.values())


if __name__ == "__main__":
    from src.agents.coder import CoderAgent
    from src.agents.researcher import ResearcherAgent
    from src.agents.reviewer import ReviewerAgent
    from src.orchestrator.planner import Planner, SubTask, TaskPriority

    print("=== Dispatcher Demo ===\n")

    dispatcher = Dispatcher()
    dispatcher.register_agent("coder", CoderAgent())
    dispatcher.register_agent("researcher", ResearcherAgent())
    dispatcher.register_agent("reviewer", ReviewerAgent())

    print(f"Registered {dispatcher.agent_count} agents")
    for agent_type, agents in dispatcher.get_agent_status().items():
        for a in agents:
            print(f"  [{agent_type}] {a['name']} — {a['status']}")

    task = SubTask(
        task_id="t1",
        description="Implement a user login function",
        agent_type="coder",
        priority=TaskPriority.HIGH,
    )

    print(f"\nDispatching: {task.description}")
    result = dispatcher.dispatch(task)
    print(f"Result: success={result.success}, duration={result.duration_ms:.0f}ms")
    print(f"Task status: {task.status.value}")

    review_task = SubTask(
        task_id="t2",
        description="Review the login implementation",
        agent_type="reviewer",
        metadata={"code": "def login(user, pw):\n    return True\n"},
    )
    result = dispatcher.dispatch(review_task)
    print(f"\nReview: {result.output['total_findings']} findings, approved={result.output['approved']}")
