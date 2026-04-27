"""Data analysis specialist agent.

Handles tasks that require data processing, statistical analysis,
and visualization. Uses the code execution tool to run analysis
scripts and produces structured reports.
"""

from __future__ import annotations

import statistics
from typing import Any

from src.agents.base_agent import AgentCapability, BaseAgent, TaskResult
from src.communication.protocol import MessageBus
from src.logging.trace import ExecutionTrace
from src.memory.shared_memory import SharedMemory
from src.tools.registry import ToolRegistry


class AnalystAgent(BaseAgent):
    """Specialist agent for data analysis and reporting.

    Performs statistical analysis, data profiling, and trend detection
    on structured datasets. Produces analysis reports with key metrics
    and insights.
    """

    DEFAULT_CAPABILITIES = [
        AgentCapability("data_profiling", "Profile dataset structure and quality", 0.9),
        AgentCapability("statistical_analysis", "Compute statistical summaries", 0.9),
        AgentCapability("trend_detection", "Identify trends and patterns", 0.8),
        AgentCapability("report_generation", "Generate analysis reports", 0.85),
    ]

    def __init__(
        self,
        agent_id: str = "analyst",
        name: str = "Data Analyst Agent",
        tool_registry: ToolRegistry | None = None,
        shared_memory: SharedMemory | None = None,
        message_bus: MessageBus | None = None,
        trace: ExecutionTrace | None = None,
    ) -> None:
        super().__init__(
            agent_id=agent_id,
            name=name,
            capabilities=self.DEFAULT_CAPABILITIES,
            tool_registry=tool_registry,
            shared_memory=shared_memory,
            message_bus=message_bus,
            trace=trace,
        )

    def process_task(self, task: dict[str, Any]) -> TaskResult:
        """Process a data analysis task.

        Supports task types: 'profile', 'analyze', 'trend'.

        Args:
            task: Task with 'data' (list of dicts) and optional 'type'.

        Returns:
            TaskResult with analysis output.
        """
        task_type = task.get("type", "analyze")
        data = task.get("data", [])

        if not data:
            return TaskResult(success=False, error="No data provided for analysis")

        if task_type == "profile":
            return self._profile(data)
        elif task_type == "trend":
            return self._detect_trends(data, task)
        else:
            return self._analyze(data, task)

    def _profile(self, data: list[dict[str, Any]]) -> TaskResult:
        """Profile a dataset's structure and quality.

        Args:
            data: List of record dictionaries.

        Returns:
            TaskResult with profiling report.
        """
        if not data:
            return TaskResult(success=False, error="Empty dataset")

        all_keys: set[str] = set()
        for record in data:
            all_keys.update(record.keys())

        columns: dict[str, dict[str, Any]] = {}
        for key in sorted(all_keys):
            values = [r.get(key) for r in data]
            non_null = [v for v in values if v is not None]
            types = set(type(v).__name__ for v in non_null)

            col_info: dict[str, Any] = {
                "type": list(types),
                "non_null_count": len(non_null),
                "null_count": len(values) - len(non_null),
                "null_pct": round((len(values) - len(non_null)) / len(values) * 100, 1),
                "unique_count": len(set(str(v) for v in non_null)),
            }

            numeric = [v for v in non_null if isinstance(v, (int, float))]
            if numeric:
                col_info["min"] = min(numeric)
                col_info["max"] = max(numeric)
                col_info["mean"] = round(statistics.mean(numeric), 2)

            columns[key] = col_info

        profile = {
            "row_count": len(data),
            "column_count": len(all_keys),
            "columns": columns,
        }

        self.write_memory("profile", profile, namespace=self.agent_id)
        return TaskResult(success=True, output=profile)

    def _analyze(self, data: list[dict[str, Any]], task: dict[str, Any]) -> TaskResult:
        """Perform statistical analysis on numeric columns.

        Args:
            data: List of record dictionaries.
            task: Task specification with optional 'columns' filter.

        Returns:
            TaskResult with statistical summary.
        """
        target_cols = task.get("columns")
        stats: dict[str, dict[str, Any]] = {}

        all_keys = set()
        for record in data:
            all_keys.update(record.keys())

        for key in sorted(all_keys):
            if target_cols and key not in target_cols:
                continue

            values = [r.get(key) for r in data if isinstance(r.get(key), (int, float))]
            if not values:
                continue

            col_stats: dict[str, Any] = {
                "count": len(values),
                "mean": round(statistics.mean(values), 4),
                "median": round(statistics.median(values), 4),
                "stdev": round(statistics.stdev(values), 4) if len(values) > 1 else 0,
                "min": min(values),
                "max": max(values),
                "range": max(values) - min(values),
            }

            q = sorted(values)
            n = len(q)
            col_stats["p25"] = q[n // 4] if n >= 4 else q[0]
            col_stats["p75"] = q[3 * n // 4] if n >= 4 else q[-1]
            col_stats["iqr"] = col_stats["p75"] - col_stats["p25"]

            stats[key] = col_stats

        analysis = {"columns_analyzed": len(stats), "statistics": stats}
        self.write_memory("analysis", analysis, namespace=self.agent_id)
        return TaskResult(success=True, output=analysis)

    def _detect_trends(self, data: list[dict[str, Any]], task: dict[str, Any]) -> TaskResult:
        """Detect trends in sequential data.

        Computes simple moving averages and direction indicators
        for numeric columns.

        Args:
            data: List of record dictionaries in sequential order.
            task: Task specification with optional 'column' to analyze.

        Returns:
            TaskResult with trend analysis.
        """
        column = task.get("column")
        if not column:
            for key in data[0]:
                if isinstance(data[0][key], (int, float)):
                    column = key
                    break

        if not column:
            return TaskResult(success=False, error="No numeric column found for trend analysis")

        values = [r[column] for r in data if column in r and isinstance(r[column], (int, float))]
        if len(values) < 3:
            return TaskResult(success=False, error="Need at least 3 data points for trend analysis")

        window = min(3, len(values))
        moving_avg = []
        for i in range(len(values) - window + 1):
            avg = statistics.mean(values[i:i + window])
            moving_avg.append(round(avg, 4))

        first_half = statistics.mean(values[:len(values) // 2])
        second_half = statistics.mean(values[len(values) // 2:])

        if second_half > first_half * 1.05:
            direction = "increasing"
        elif second_half < first_half * 0.95:
            direction = "decreasing"
        else:
            direction = "stable"

        trend = {
            "column": column,
            "data_points": len(values),
            "direction": direction,
            "moving_average": moving_avg,
            "first_half_mean": round(first_half, 4),
            "second_half_mean": round(second_half, 4),
            "change_pct": round((second_half - first_half) / first_half * 100, 2) if first_half else 0,
        }

        self.write_memory("trend", trend, namespace=self.agent_id)
        return TaskResult(success=True, output=trend)


if __name__ == "__main__":
    print("=== Data Analyst Agent Demo ===\n")

    agent = AnalystAgent(shared_memory=SharedMemory())

    dataset = [
        {"name": "Alice", "age": 30, "salary": 75000, "dept": "eng"},
        {"name": "Bob", "age": 25, "salary": 65000, "dept": "eng"},
        {"name": "Carol", "age": 35, "salary": 85000, "dept": "mgmt"},
        {"name": "Dave", "age": 28, "salary": 70000, "dept": "eng"},
        {"name": "Eve", "age": 32, "salary": 90000, "dept": "mgmt"},
        {"name": "Frank", "age": None, "salary": 60000, "dept": "ops"},
    ]

    result = agent.run({"type": "profile", "data": dataset})
    print("Profile:")
    for col, info in result.output["columns"].items():
        print(f"  {col}: {info['type']}, nulls={info['null_count']}")

    result = agent.run({"type": "analyze", "data": dataset, "columns": ["salary", "age"]})
    print(f"\nStatistics:")
    for col, stats in result.output["statistics"].items():
        print(f"  {col}: mean={stats['mean']}, median={stats['median']}, stdev={stats['stdev']}")

    time_series = [{"month": i, "revenue": 1000 + i * 150 + (i % 3) * 50} for i in range(1, 13)]
    result = agent.run({"type": "trend", "data": time_series, "column": "revenue"})
    print(f"\nTrend: {result.output['direction']} ({result.output['change_pct']}% change)")
