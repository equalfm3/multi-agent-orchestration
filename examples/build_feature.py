"""Multi-agent feature building example.

Demonstrates the full orchestration pipeline: a planner decomposes
a feature request into subtasks, the dispatcher routes them to
specialist agents (researcher, coder, reviewer), and the monitor
tracks progress with approval gates.

Usage:
    python -m examples.build_feature --task "Add user authentication to the Flask app"
"""

from __future__ import annotations

import argparse
import sys
import os

# Allow running from the project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.coder import CoderAgent
from src.agents.researcher import ResearcherAgent
from src.agents.reviewer import ReviewerAgent
from src.communication.protocol import MessageBus
from src.logging.trace import ExecutionTrace
from src.memory.shared_memory import SharedMemory
from src.orchestrator.dispatcher import Dispatcher
from src.orchestrator.monitor import ApprovalStatus, ExecutionMonitor
from src.orchestrator.planner import Planner, TaskStatus
from src.tools.registry import ToolRegistry
from src.tools.web_search import WebSearchTool


def run_feature_build(task_description: str, require_approval: bool = False) -> None:
    """Execute a multi-agent feature build pipeline.

    Args:
        task_description: Natural language description of the feature.
        require_approval: Whether to require human approval at each step.
    """
    print("=" * 60)
    print("Multi-Agent Feature Build")
    print("=" * 60)
    print(f"\nTask: {task_description}\n")

    # --- Infrastructure setup ---
    memory = SharedMemory()
    bus = MessageBus()
    trace = ExecutionTrace()
    registry = ToolRegistry()

    WebSearchTool().register(registry)

    # --- Create agents ---
    researcher = ResearcherAgent(
        tool_registry=registry, shared_memory=memory,
        message_bus=bus, trace=trace,
    )
    coder = CoderAgent(
        shared_memory=memory, message_bus=bus, trace=trace,
    )
    reviewer = ReviewerAgent(
        shared_memory=memory, message_bus=bus, trace=trace,
    )

    # --- Set up orchestrator ---
    planner = Planner()
    dispatcher = Dispatcher()
    dispatcher.register_agent("researcher", researcher)
    dispatcher.register_agent("coder", coder)
    dispatcher.register_agent("reviewer", reviewer)

    monitor = ExecutionMonitor(trace=trace)

    # --- Plan ---
    print("📋 Planning...")
    plan = planner.create_plan(task_description, require_approval=require_approval)
    print(f"   Plan {plan.plan_id}: {len(plan.subtasks)} subtasks\n")

    for task in plan.subtasks:
        deps = f" (after {', '.join(task.dependencies)})" if task.dependencies else ""
        print(f"   {task.task_id}: [{task.agent_type}] {task.description}{deps}")

    # --- Execute ---
    print("\n🚀 Executing...\n")
    iteration = 0
    max_iterations = len(plan.subtasks) + 2

    while not plan.is_complete and iteration < max_iterations:
        iteration += 1
        ready_tasks = plan.get_ready_tasks()

        if not ready_tasks:
            failed = [t for t in plan.subtasks if t.status == TaskStatus.FAILED]
            if failed:
                print(f"   ❌ Blocked: {len(failed)} tasks failed")
                break
            continue

        for task in ready_tasks:
            print(f"   ▶ {task.task_id}: {task.description[:50]}...")

            if plan.requires_approval:
                status = monitor.request_approval(task, task.description, risk_level="medium")
                if status != ApprovalStatus.APPROVED:
                    print(f"     ⛔ Not approved")
                    continue

            result = dispatcher.dispatch(task)

            icon = "✅" if result.success else "❌"
            print(f"     {icon} {result.duration_ms:.0f}ms", end="")
            if result.error:
                print(f" — {result.error}")
            else:
                print()

    # --- Report ---
    print(f"\n{'=' * 60}")
    print("📊 Execution Report")
    print(f"{'=' * 60}")

    dashboard = monitor.get_dashboard(plan)
    health = dashboard["plan"]
    print(f"\n   Health: {health['health']}")
    print(f"   Progress: {health['progress']:.0%}")
    print(f"   Completed: {health['completed']}/{health['total']}")
    print(f"   Failed: {health['failed']}")

    print(f"\n   Trace: {trace.event_count} events")
    timeline = trace.get_timeline()
    for entry in timeline[:10]:
        print(f"     [{entry['t']:6.3f}s] {entry['agent']:12s} {entry['type']}")

    print(f"\n   Shared memory keys: {memory.list_keys()}")


def main() -> None:
    """Entry point for the build feature example."""
    parser = argparse.ArgumentParser(description="Multi-agent feature building")
    parser.add_argument(
        "--task",
        default="Build user authentication with JWT tokens for a Flask web app",
        help="Feature description to build",
    )
    parser.add_argument(
        "--approve",
        action="store_true",
        help="Require approval at each step",
    )
    args = parser.parse_args()

    run_feature_build(args.task, require_approval=args.approve)


if __name__ == "__main__":
    main()
