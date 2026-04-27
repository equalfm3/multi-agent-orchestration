"""Multi-agent research report example.

Demonstrates using the researcher and analyst agents together to
investigate a topic, gather data, analyze findings, and produce
a structured report.

Usage:
    python -m examples.research_report --topic "Python web framework comparison"
"""

from __future__ import annotations

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.agents.analyst import AnalystAgent
from src.agents.researcher import ResearcherAgent
from src.communication.protocol import MessageBus
from src.logging.trace import ExecutionTrace
from src.memory.shared_memory import SharedMemory
from src.orchestrator.dispatcher import Dispatcher
from src.orchestrator.monitor import ExecutionMonitor
from src.orchestrator.planner import Planner, SubTask, TaskPriority, TaskStatus
from src.tools.registry import ToolRegistry
from src.tools.web_search import WebSearchTool


def run_research_report(topic: str) -> dict:
    """Execute a multi-agent research pipeline.

    Args:
        topic: The research topic to investigate.

    Returns:
        Final report dictionary.
    """
    print("=" * 60)
    print("Multi-Agent Research Report")
    print("=" * 60)
    print(f"\nTopic: {topic}\n")

    # --- Infrastructure ---
    memory = SharedMemory()
    bus = MessageBus()
    trace = ExecutionTrace()
    registry = ToolRegistry()
    WebSearchTool().register(registry)

    # --- Agents ---
    researcher = ResearcherAgent(
        tool_registry=registry, shared_memory=memory,
        message_bus=bus, trace=trace,
    )
    analyst = AnalystAgent(
        shared_memory=memory, message_bus=bus, trace=trace,
    )

    # --- Dispatcher ---
    dispatcher = Dispatcher()
    dispatcher.register_agent("researcher", researcher)
    dispatcher.register_agent("analyst", analyst)

    monitor = ExecutionMonitor(trace=trace)

    # --- Custom plan for research ---
    subtasks = [
        SubTask(
            task_id="r1",
            description=f"Search for information on {topic}",
            agent_type="researcher",
            priority=TaskPriority.HIGH,
            metadata={"type": "search", "queries": [topic, f"{topic} comparison", f"{topic} best practices"]},
        ),
        SubTask(
            task_id="r2",
            description=f"Summarize findings on {topic}",
            agent_type="researcher",
            dependencies=["r1"],
            metadata={"type": "summarize"},
        ),
        SubTask(
            task_id="r3",
            description="Analyze research data",
            agent_type="analyst",
            dependencies=["r1"],
            metadata={
                "type": "profile",
                "data": [
                    {"framework": "Flask", "stars": 65000, "contributors": 700, "age_years": 13},
                    {"framework": "Django", "stars": 73000, "contributors": 2200, "age_years": 18},
                    {"framework": "FastAPI", "stars": 68000, "contributors": 500, "age_years": 5},
                    {"framework": "Tornado", "stars": 21000, "contributors": 400, "age_years": 14},
                ],
            },
        ),
    ]

    from src.orchestrator.planner import ExecutionPlan
    plan = ExecutionPlan(plan_id="research-1", goal=topic, subtasks=subtasks)

    # --- Execute ---
    print("🔍 Executing research pipeline...\n")
    iteration = 0
    results: dict[str, dict] = {}

    while not plan.is_complete and iteration < 10:
        iteration += 1
        ready = plan.get_ready_tasks()

        if not ready:
            if any(t.status == TaskStatus.FAILED for t in plan.subtasks):
                break
            continue

        for task in ready:
            print(f"  ▶ {task.task_id}: {task.description[:55]}...")
            result = dispatcher.dispatch(task)
            icon = "✅" if result.success else "❌"
            print(f"    {icon} {result.duration_ms:.0f}ms")

            if result.success and result.output:
                results[task.task_id] = result.output

    # --- Compile report ---
    print(f"\n{'=' * 60}")
    print("📄 Research Report")
    print(f"{'=' * 60}")

    search_results = results.get("r1", {})
    summary = results.get("r2", {})
    analysis = results.get("r3", {})

    print(f"\n📌 Topic: {topic}")
    print(f"   Sources found: {search_results.get('source_count', 0)}")

    if summary:
        print(f"\n📝 Key Findings:")
        for point in summary.get("key_points", [])[:5]:
            print(f"   • {point}")

    if analysis:
        print(f"\n📊 Data Analysis:")
        print(f"   Rows: {analysis.get('row_count', 'N/A')}")
        print(f"   Columns: {analysis.get('column_count', 'N/A')}")
        for col, info in analysis.get("columns", {}).items():
            extras = []
            if "mean" in info:
                extras.append(f"mean={info['mean']}")
            if "min" in info:
                extras.append(f"range=[{info['min']}, {info['max']}]")
            extra_str = f" ({', '.join(extras)})" if extras else ""
            print(f"   • {col}: {info['type']}{extra_str}")

    # --- Trace summary ---
    print(f"\n📈 Execution Trace: {trace.event_count} events")
    trace_summary = trace.summary()
    for agent, count in trace_summary["by_agent"].items():
        print(f"   {agent}: {count} events")

    dashboard = monitor.get_dashboard(plan)
    print(f"\n   Final health: {dashboard['plan']['health']}")
    print(f"   Progress: {dashboard['plan']['progress']:.0%}")

    return {"search": search_results, "summary": summary, "analysis": analysis}


def main() -> None:
    """Entry point for the research report example."""
    parser = argparse.ArgumentParser(description="Multi-agent research report")
    parser.add_argument(
        "--topic",
        default="Python web framework comparison",
        help="Research topic",
    )
    args = parser.parse_args()

    run_research_report(args.topic)


if __name__ == "__main__":
    main()
