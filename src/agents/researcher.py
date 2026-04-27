"""Research and information gathering specialist agent.

Handles tasks that require finding, synthesizing, and summarizing
information. Uses the web search tool to gather data and stores
findings in shared memory and the knowledge base.
"""

from __future__ import annotations

from typing import Any

from src.agents.base_agent import AgentCapability, BaseAgent, TaskResult
from src.communication.protocol import MessageBus
from src.logging.trace import ExecutionTrace
from src.memory.shared_memory import SharedMemory
from src.tools.registry import ToolRegistry


class ResearcherAgent(BaseAgent):
    """Specialist agent for research and information gathering.

    Searches for information, synthesizes findings from multiple
    sources, and produces structured research summaries. Stores
    findings in shared memory for other agents to consume.
    """

    DEFAULT_CAPABILITIES = [
        AgentCapability("web_research", "Search and synthesize web information", 0.9),
        AgentCapability("summarization", "Summarize findings into reports", 0.85),
        AgentCapability("fact_checking", "Verify claims against sources", 0.8),
        AgentCapability("literature_review", "Review technical literature", 0.85),
    ]

    def __init__(
        self,
        agent_id: str = "researcher",
        name: str = "Researcher Agent",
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
        """Process a research task.

        Supports task types: 'search', 'summarize', 'fact_check'.
        Falls back to search for unrecognized types.

        Args:
            task: Task dict with 'description' and optional 'type',
                  'queries', 'sources' keys.

        Returns:
            TaskResult with research findings.
        """
        task_type = task.get("type", "search")

        if task_type == "search":
            return self._search(task)
        elif task_type == "summarize":
            return self._summarize(task)
        elif task_type == "fact_check":
            return self._fact_check(task)
        else:
            return self._search(task)

    def _search(self, task: dict[str, Any]) -> TaskResult:
        """Search for information on a topic.

        Executes one or more search queries and aggregates results.
        Stores findings in shared memory under the researcher namespace.

        Args:
            task: Task with 'description' or 'queries' list.

        Returns:
            TaskResult with aggregated search results.
        """
        queries = task.get("queries", [task.get("description", "")])
        all_results: list[dict[str, Any]] = []
        tool_calls = 0

        for query in queries:
            if self._tools:
                result = self.use_tool("web_search", query=query, max_results=3)
                tool_calls += 1
                if result.success and result.output:
                    for sr in result.output:
                        all_results.append({
                            "query": query,
                            "title": sr.title,
                            "url": sr.url,
                            "snippet": sr.snippet,
                            "relevance": sr.relevance,
                        })
            else:
                all_results.append({
                    "query": query,
                    "title": f"Simulated result for: {query}",
                    "url": f"https://example.com/{query.replace(' ', '-')}",
                    "snippet": f"Information about {query}.",
                    "relevance": 0.7,
                })

        findings = {
            "topic": task.get("description", ""),
            "sources": all_results,
            "source_count": len(all_results),
        }

        self.write_memory("findings", findings, namespace=self.agent_id)

        return TaskResult(success=True, output=findings, tool_calls=tool_calls)

    def _summarize(self, task: dict[str, Any]) -> TaskResult:
        """Summarize previously gathered research.

        Reads findings from shared memory and produces a structured
        summary with key points and source references.

        Args:
            task: Task with 'description'.

        Returns:
            TaskResult with structured summary.
        """
        findings = self.read_memory("findings", namespace=self.agent_id)
        if not findings:
            return TaskResult(success=False, error="No findings to summarize. Run a search first.")

        sources = findings.get("sources", [])
        key_points = []
        for source in sources[:5]:
            key_points.append(f"From {source['title']}: {source['snippet']}")

        summary = {
            "topic": findings.get("topic", ""),
            "key_points": key_points,
            "source_count": len(sources),
            "top_sources": [s["url"] for s in sources[:3]],
        }

        self.write_memory("summary", summary, namespace=self.agent_id)
        return TaskResult(success=True, output=summary)

    def _fact_check(self, task: dict[str, Any]) -> TaskResult:
        """Verify a claim by searching for supporting evidence.

        Args:
            task: Task with 'claim' to verify.

        Returns:
            TaskResult with verification status and evidence.
        """
        claim = task.get("claim", task.get("description", ""))

        search_task = {"description": claim, "queries": [claim]}
        search_result = self._search(search_task)

        if not search_result.success:
            return TaskResult(success=False, error="Could not search for evidence")

        sources = search_result.output.get("sources", [])
        high_relevance = [s for s in sources if s.get("relevance", 0) > 0.6]

        verification = {
            "claim": claim,
            "evidence_found": len(high_relevance) > 0,
            "confidence": min(0.9, len(high_relevance) * 0.3),
            "supporting_sources": high_relevance[:3],
        }

        return TaskResult(
            success=True,
            output=verification,
            tool_calls=search_result.tool_calls,
        )


if __name__ == "__main__":
    from src.memory.shared_memory import SharedMemory
    from src.tools.registry import ToolRegistry
    from src.tools.web_search import WebSearchTool

    print("=== Researcher Agent Demo ===\n")

    memory = SharedMemory()
    registry = ToolRegistry()
    WebSearchTool().register(registry)

    agent = ResearcherAgent(tool_registry=registry, shared_memory=memory)

    result = agent.run({
        "description": "Flask authentication best practices",
        "type": "search",
    })
    print(f"Search found {result.output['source_count']} sources:")
    for src in result.output["sources"][:3]:
        print(f"  [{src['relevance']:.1f}] {src['title']}")

    result = agent.run({"type": "summarize"})
    print(f"\nSummary:")
    for point in result.output["key_points"]:
        print(f"  - {point}")

    result = agent.run({
        "type": "fact_check",
        "claim": "Python Flask supports JWT authentication",
    })
    print(f"\nFact check: evidence_found={result.output['evidence_found']}, "
          f"confidence={result.output['confidence']:.1f}")
