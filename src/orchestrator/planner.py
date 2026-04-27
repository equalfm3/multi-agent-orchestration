"""Task decomposition and planning engine.

The planner takes a high-level task description and breaks it into
subtasks that can be assigned to specialist agents. It determines
dependencies between subtasks, estimates complexity, and produces
an execution plan.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(Enum):
    """Lifecycle states for a planned task."""

    PENDING = "pending"
    READY = "ready"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"
    BLOCKED = "blocked"


class TaskPriority(Enum):
    """Priority levels for task scheduling."""

    LOW = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3


@dataclass
class SubTask:
    """A single subtask in an execution plan."""

    task_id: str
    description: str
    agent_type: str
    dependencies: list[str] = field(default_factory=list)
    priority: TaskPriority = TaskPriority.MEDIUM
    status: TaskStatus = TaskStatus.PENDING
    estimated_duration_s: float = 30.0
    result: Any = None
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def is_ready(self) -> bool:
        """Check if all dependencies are satisfied."""
        return self.status == TaskStatus.READY

    def to_dict(self) -> dict[str, Any]:
        """Serialize to dictionary."""
        return {
            "task_id": self.task_id, "description": self.description,
            "agent_type": self.agent_type, "dependencies": self.dependencies,
            "priority": self.priority.value, "status": self.status.value,
        }


@dataclass
class ExecutionPlan:
    """A complete plan for executing a high-level task."""

    plan_id: str
    goal: str
    subtasks: list[SubTask] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    requires_approval: bool = False

    @property
    def is_complete(self) -> bool:
        """Check if all subtasks are completed."""
        return all(t.status == TaskStatus.COMPLETED for t in self.subtasks)

    @property
    def progress(self) -> float:
        """Fraction of subtasks completed."""
        if not self.subtasks:
            return 1.0
        done = sum(1 for t in self.subtasks if t.status == TaskStatus.COMPLETED)
        return done / len(self.subtasks)

    def get_ready_tasks(self) -> list[SubTask]:
        """Get tasks whose dependencies are all satisfied."""
        completed_ids = {t.task_id for t in self.subtasks if t.status == TaskStatus.COMPLETED}
        ready = []
        for task in self.subtasks:
            if task.status != TaskStatus.PENDING:
                continue
            if all(dep in completed_ids for dep in task.dependencies):
                task.status = TaskStatus.READY
                ready.append(task)
        return ready


# Keyword-to-agent mapping for task decomposition
_AGENT_KEYWORDS: dict[str, list[str]] = {
    "researcher": ["research", "find", "search", "investigate", "learn", "study", "review literature"],
    "coder": ["implement", "code", "build", "create", "write", "develop", "program", "fix"],
    "reviewer": ["review", "check", "audit", "verify", "validate", "test", "inspect"],
    "analyst": ["analyze", "data", "statistics", "metrics", "report", "trend", "measure"],
}

# Patterns for decomposing common task types
_DECOMPOSITION_TEMPLATES: dict[str, list[dict[str, str]]] = {
    "build_feature": [
        {"description": "Research best practices and patterns for {topic}", "agent": "researcher"},
        {"description": "Implement {topic}", "agent": "coder"},
        {"description": "Review implementation of {topic}", "agent": "reviewer"},
    ],
    "analyze_data": [
        {"description": "Profile the dataset structure", "agent": "analyst"},
        {"description": "Perform statistical analysis", "agent": "analyst"},
        {"description": "Generate analysis report", "agent": "analyst"},
    ],
    "research_topic": [
        {"description": "Search for information on {topic}", "agent": "researcher"},
        {"description": "Summarize findings on {topic}", "agent": "researcher"},
    ],
}


class Planner:
    """Task decomposition and planning engine.

    Takes high-level task descriptions and produces execution plans
    with subtasks, dependencies, and agent assignments. Uses keyword
    matching and templates to determine the decomposition strategy.
    """

    def __init__(self) -> None:
        self._plan_counter = 0

    def create_plan(
        self,
        goal: str,
        context: dict[str, Any] | None = None,
        require_approval: bool = False,
    ) -> ExecutionPlan:
        """Decompose a goal into an execution plan.

        Analyzes the goal text to determine the task type, then
        applies the appropriate decomposition template. Falls back
        to keyword-based agent assignment for novel tasks.

        Args:
            goal: High-level task description.
            context: Additional context for planning.
            require_approval: Whether to flag for human approval.

        Returns:
            ExecutionPlan with ordered subtasks.
        """
        self._plan_counter += 1
        plan_id = f"plan-{self._plan_counter}"

        template_key = self._detect_template(goal)
        if template_key:
            subtasks = self._apply_template(template_key, goal, plan_id)
        else:
            subtasks = self._decompose_freeform(goal, plan_id)

        plan = ExecutionPlan(
            plan_id=plan_id,
            goal=goal,
            subtasks=subtasks,
            requires_approval=require_approval,
        )

        return plan

    def _detect_template(self, goal: str) -> str | None:
        """Detect which decomposition template fits the goal.

        Args:
            goal: The goal text.

        Returns:
            Template key, or None if no template matches.
        """
        goal_lower = goal.lower()
        if any(kw in goal_lower for kw in ["build", "implement", "create", "add"]):
            return "build_feature"
        if any(kw in goal_lower for kw in ["analyze", "data", "statistics"]):
            return "analyze_data"
        if any(kw in goal_lower for kw in ["research", "investigate", "study"]):
            return "research_topic"
        return None

    def _apply_template(self, template_key: str, goal: str, plan_id: str) -> list[SubTask]:
        """Apply a decomposition template to create subtasks.

        Args:
            template_key: Which template to use.
            goal: The original goal for variable substitution.
            plan_id: Parent plan ID for task ID generation.

        Returns:
            List of SubTask objects with dependencies.
        """
        template = _DECOMPOSITION_TEMPLATES[template_key]
        topic = goal
        subtasks: list[SubTask] = []

        for i, step in enumerate(template):
            task_id = f"{plan_id}-t{i + 1}"
            desc = step["description"].replace("{topic}", topic)
            deps = [f"{plan_id}-t{i}"] if i > 0 else []

            subtasks.append(SubTask(
                task_id=task_id,
                description=desc,
                agent_type=step["agent"],
                dependencies=deps,
                priority=TaskPriority.MEDIUM,
                estimated_duration_s=30.0,
            ))

        return subtasks

    def _decompose_freeform(self, goal: str, plan_id: str) -> list[SubTask]:
        """Decompose a goal without a matching template.

        Uses keyword analysis to assign agent types and creates
        a linear chain of subtasks.

        Args:
            goal: The goal text.
            plan_id: Parent plan ID.

        Returns:
            List of SubTask objects.
        """
        agent_type = self._infer_agent(goal)
        return [SubTask(
            task_id=f"{plan_id}-t1",
            description=goal,
            agent_type=agent_type,
            priority=TaskPriority.MEDIUM,
        )]

    def _infer_agent(self, text: str) -> str:
        """Infer the best agent type from task text.

        Args:
            text: Task description.

        Returns:
            Agent type string.
        """
        text_lower = text.lower()
        scores: dict[str, int] = {}
        for agent, keywords in _AGENT_KEYWORDS.items():
            scores[agent] = sum(1 for kw in keywords if kw in text_lower)

        if max(scores.values(), default=0) == 0:
            return "coder"

        return max(scores, key=lambda k: scores[k])


if __name__ == "__main__":
    print("=== Planner Demo ===\n")

    planner = Planner()

    plan = planner.create_plan("Build user authentication with JWT tokens")
    print(f"Plan: {plan.plan_id} — {plan.goal}")
    print(f"Subtasks ({len(plan.subtasks)}):")
    for task in plan.subtasks:
        deps = f" (after {task.dependencies})" if task.dependencies else ""
        print(f"  {task.task_id}: [{task.agent_type}] {task.description}{deps}")

    ready = plan.get_ready_tasks()
    print(f"\nReady to execute: {[t.task_id for t in ready]}")

    ready[0].status = TaskStatus.COMPLETED
    ready = plan.get_ready_tasks()
    print(f"After completing first task: {[t.task_id for t in ready]}")

    print(f"Progress: {plan.progress:.0%}")

    plan2 = planner.create_plan("Analyze sales data for Q4 trends")
    print(f"\nPlan: {plan2.plan_id} — {plan2.goal}")
    for task in plan2.subtasks:
        print(f"  {task.task_id}: [{task.agent_type}] {task.description}")
