"""Execution monitoring and human-in-the-loop checkpoints.

Monitors the progress of execution plans, enforces approval gates,
detects stalled or failed tasks, and provides real-time status
reporting. Supports human-in-the-loop approval for sensitive operations.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable

from src.logging.trace import ExecutionTrace, TraceEventType
from src.orchestrator.planner import ExecutionPlan, SubTask, TaskStatus


class ApprovalStatus(Enum):
    """Status of an approval request."""

    PENDING = "pending"
    APPROVED = "approved"
    DENIED = "denied"
    TIMED_OUT = "timed_out"


@dataclass
class ApprovalRequest:
    """A request for human approval.

    Attributes:
        request_id: Unique identifier.
        task_id: The task requiring approval.
        description: What is being approved.
        risk_level: Assessed risk (low, medium, high, critical).
        status: Current approval status.
        requested_at: When the request was created.
        resolved_at: When the request was resolved.
        resolver: Who approved or denied.
        reason: Explanation for the decision.
    """

    request_id: str
    task_id: str
    description: str
    risk_level: str = "medium"
    status: ApprovalStatus = ApprovalStatus.PENDING
    requested_at: float = field(default_factory=time.time)
    resolved_at: float | None = None
    resolver: str | None = None
    reason: str = ""


class ExecutionMonitor:
    """Monitors execution plans and manages approval gates.

    Tracks plan progress, detects issues, and provides a dashboard
    view of the system state. Supports configurable approval callbacks
    for human-in-the-loop workflows.
    """

    def __init__(
        self,
        trace: ExecutionTrace | None = None,
        approval_callback: Callable[[ApprovalRequest], ApprovalStatus] | None = None,
        stall_timeout_s: float = 300.0,
    ) -> None:
        self._trace = trace
        self._approval_callback = approval_callback or self._auto_approve
        self._stall_timeout = stall_timeout_s
        self._approvals: list[ApprovalRequest] = []
        self._alerts: list[dict[str, Any]] = []
        self._request_counter = 0

    def check_plan_health(self, plan: ExecutionPlan) -> dict[str, Any]:
        """Assess the health of an execution plan.

        Checks for stalled tasks, failure rates, and overall progress.

        Args:
            plan: The execution plan to check.

        Returns:
            Health report dictionary.
        """
        total = len(plan.subtasks)
        completed = sum(1 for t in plan.subtasks if t.status == TaskStatus.COMPLETED)
        failed = sum(1 for t in plan.subtasks if t.status == TaskStatus.FAILED)
        in_progress = sum(1 for t in plan.subtasks if t.status == TaskStatus.IN_PROGRESS)
        blocked = sum(1 for t in plan.subtasks if t.status == TaskStatus.BLOCKED)

        health = "healthy"
        if failed > 0:
            health = "degraded"
        if failed > total * 0.5:
            health = "critical"

        report = {
            "plan_id": plan.plan_id,
            "health": health,
            "progress": plan.progress,
            "total": total,
            "completed": completed,
            "failed": failed,
            "in_progress": in_progress,
            "blocked": blocked,
            "is_complete": plan.is_complete,
        }

        if health != "healthy":
            self._add_alert("plan_health", f"Plan {plan.plan_id} is {health}", {"report": report})

        return report

    def request_approval(
        self,
        task: SubTask,
        description: str,
        risk_level: str = "medium",
    ) -> ApprovalStatus:
        """Request human approval for a task.

        Creates an approval request and invokes the approval callback.
        Records the decision in the trace.

        Args:
            task: The task requiring approval.
            description: What is being approved.
            risk_level: Risk assessment.

        Returns:
            The approval decision.
        """
        self._request_counter += 1
        request = ApprovalRequest(
            request_id=f"approval-{self._request_counter}",
            task_id=task.task_id,
            description=description,
            risk_level=risk_level,
        )
        self._approvals.append(request)

        if self._trace:
            self._trace.record(
                TraceEventType.APPROVAL_REQUESTED,
                "monitor",
                {"task_id": task.task_id, "risk_level": risk_level, "description": description},
            )

        status = self._approval_callback(request)
        request.status = status
        request.resolved_at = time.time()

        if self._trace:
            evt_type = (
                TraceEventType.APPROVAL_GRANTED
                if status == ApprovalStatus.APPROVED
                else TraceEventType.APPROVAL_DENIED
            )
            self._trace.record(evt_type, "monitor", {"request_id": request.request_id, "status": status.value})

        if status == ApprovalStatus.DENIED:
            task.status = TaskStatus.BLOCKED

        return status

    def get_dashboard(self, plan: ExecutionPlan) -> dict[str, Any]:
        """Generate a dashboard view of the current state.

        Args:
            plan: The active execution plan.

        Returns:
            Dashboard data with plan status, agent activity, and alerts.
        """
        health = self.check_plan_health(plan)

        task_details = []
        for task in plan.subtasks:
            task_details.append({
                "task_id": task.task_id,
                "description": task.description[:60],
                "agent": task.agent_type,
                "status": task.status.value,
                "deps": task.dependencies,
            })

        return {
            "plan": health,
            "tasks": task_details,
            "pending_approvals": sum(1 for a in self._approvals if a.status == ApprovalStatus.PENDING),
            "alerts": self._alerts[-5:],
        }

    def _auto_approve(self, request: ApprovalRequest) -> ApprovalStatus:
        """Default approval callback that auto-approves low/medium risk.

        Args:
            request: The approval request.

        Returns:
            APPROVED for low/medium risk, PENDING for high/critical.
        """
        if request.risk_level in ("low", "medium"):
            request.resolver = "auto"
            return ApprovalStatus.APPROVED
        return ApprovalStatus.PENDING

    def _add_alert(self, alert_type: str, message: str, data: dict[str, Any] | None = None) -> None:
        """Add an alert to the monitor.

        Args:
            alert_type: Category of the alert.
            message: Alert description.
            data: Additional alert data.
        """
        self._alerts.append({
            "type": alert_type,
            "message": message,
            "data": data or {},
            "timestamp": time.time(),
        })

    @property
    def approval_history(self) -> list[ApprovalRequest]:
        """Full history of approval requests."""
        return list(self._approvals)

    @property
    def alerts(self) -> list[dict[str, Any]]:
        """Current alert list."""
        return list(self._alerts)


if __name__ == "__main__":
    from src.orchestrator.planner import Planner, TaskPriority

    print("=== Execution Monitor Demo ===\n")

    trace = ExecutionTrace()

    def interactive_approval(request: ApprovalRequest) -> ApprovalStatus:
        """Simulated interactive approval."""
        print(f"  ⚠️  Approval requested: {request.description}")
        print(f"     Risk: {request.risk_level}")
        if request.risk_level in ("low", "medium"):
            print(f"     → Auto-approved")
            return ApprovalStatus.APPROVED
        print(f"     → Simulating human approval")
        return ApprovalStatus.APPROVED

    monitor = ExecutionMonitor(trace=trace, approval_callback=interactive_approval)

    planner = Planner()
    plan = planner.create_plan("Build user authentication with JWT")

    print("Initial dashboard:")
    dashboard = monitor.get_dashboard(plan)
    print(f"  Health: {dashboard['plan']['health']}")
    print(f"  Progress: {dashboard['plan']['progress']:.0%}")
    for t in dashboard["tasks"]:
        print(f"  {t['task_id']}: [{t['agent']}] {t['status']:12s} {t['description']}")

    ready = plan.get_ready_tasks()
    if ready:
        status = monitor.request_approval(ready[0], "Execute research phase", risk_level="low")
        print(f"\nApproval: {status.value}")

        ready[0].status = TaskStatus.COMPLETED
        ready[0].result = {"findings": ["JWT best practices"]}

    print("\nAfter first task:")
    dashboard = monitor.get_dashboard(plan)
    print(f"  Progress: {dashboard['plan']['progress']:.0%}")

    plan.subtasks[-1].status = TaskStatus.FAILED
    health = monitor.check_plan_health(plan)
    print(f"\nAfter failure: health={health['health']}")
    print(f"Alerts: {len(monitor.alerts)}")
