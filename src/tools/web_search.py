"""Web search tool for agents.

Provides a simulated web search capability that agents can use to find
information. In production, this would wrap a real search API (Google,
Bing, etc.). The simulation returns plausible results for demonstration.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

from src.tools.registry import ToolParameter, ToolRegistry, ToolSchema


@dataclass
class SearchResult:
    """A single search result.

    Attributes:
        title: Page title.
        url: Page URL.
        snippet: Brief excerpt from the page.
        relevance: Relevance score from 0 to 1.
    """

    title: str
    url: str
    snippet: str
    relevance: float = 1.0


class WebSearchTool:
    """Simulated web search tool for agent use.

    Generates deterministic search results based on the query hash.
    In production, replace _execute with a real API call.
    """

    TOOL_NAME = "web_search"

    # Simulated knowledge base for demo purposes
    _KNOWLEDGE: dict[str, list[dict[str, str]]] = {
        "python": [
            {"title": "Python Documentation", "url": "https://docs.python.org", "snippet": "Official Python language reference and standard library docs."},
            {"title": "Real Python Tutorials", "url": "https://realpython.com", "snippet": "Practical Python tutorials for developers of all levels."},
        ],
        "flask": [
            {"title": "Flask Documentation", "url": "https://flask.palletsprojects.com", "snippet": "Flask is a lightweight WSGI web application framework."},
            {"title": "Flask Mega-Tutorial", "url": "https://blog.miguelgrinberg.com", "snippet": "Comprehensive Flask tutorial covering auth, databases, and deployment."},
        ],
        "authentication": [
            {"title": "OWASP Auth Cheatsheet", "url": "https://cheatsheetseries.owasp.org", "snippet": "Best practices for implementing authentication securely."},
            {"title": "JWT Introduction", "url": "https://jwt.io/introduction", "snippet": "JSON Web Tokens are a compact way to represent claims between parties."},
        ],
        "database": [
            {"title": "SQLAlchemy Docs", "url": "https://docs.sqlalchemy.org", "snippet": "The Python SQL toolkit and Object Relational Mapper."},
        ],
    }

    def __init__(self, rate_limit_per_minute: int = 30) -> None:
        self._rate_limit = rate_limit_per_minute
        self._call_times: list[float] = []
        self._cache: dict[str, list[SearchResult]] = {}

    def _check_rate_limit(self) -> bool:
        """Check if we're within the rate limit.

        Returns:
            True if the call is allowed.
        """
        now = time.time()
        self._call_times = [t for t in self._call_times if now - t < 60]
        return len(self._call_times) < self._rate_limit

    def search(self, query: str, max_results: int = 5) -> list[SearchResult]:
        """Execute a web search query.

        Args:
            query: The search query string.
            max_results: Maximum number of results to return.

        Returns:
            List of SearchResult objects.

        Raises:
            RuntimeError: If rate limit is exceeded.
        """
        if not self._check_rate_limit():
            raise RuntimeError("Search rate limit exceeded")

        self._call_times.append(time.time())

        cache_key = f"{query}:{max_results}"
        if cache_key in self._cache:
            return self._cache[cache_key]

        results = self._execute(query, max_results)
        self._cache[cache_key] = results
        return results

    def _execute(self, query: str, max_results: int) -> list[SearchResult]:
        """Generate search results for a query.

        Uses keyword matching against the simulated knowledge base,
        falling back to hash-based generation for unknown queries.

        Args:
            query: The search query.
            max_results: Maximum results.

        Returns:
            List of SearchResult objects.
        """
        results: list[SearchResult] = []
        query_lower = query.lower()

        for keyword, entries in self._KNOWLEDGE.items():
            if keyword in query_lower:
                for entry in entries:
                    relevance = 0.9 if keyword == query_lower else 0.7
                    results.append(SearchResult(
                        title=entry["title"],
                        url=entry["url"],
                        snippet=entry["snippet"],
                        relevance=relevance,
                    ))

        if not results:
            query_hash = hashlib.md5(query.encode()).hexdigest()  # noqa: S324
            for i in range(min(3, max_results)):
                results.append(SearchResult(
                    title=f"Result {i + 1} for: {query}",
                    url=f"https://example.com/{query_hash[:8]}/{i}",
                    snippet=f"Information about {query} from source {i + 1}.",
                    relevance=0.5 - (i * 0.1),
                ))

        results.sort(key=lambda r: r.relevance, reverse=True)
        return results[:max_results]

    def register(self, registry: ToolRegistry) -> None:
        """Register this tool with a ToolRegistry.

        Args:
            registry: The registry to register with.
        """
        schema = ToolSchema(
            name=self.TOOL_NAME,
            description="Search the web for information",
            parameters=[
                ToolParameter("query", "str", "Search query", required=True),
                ToolParameter("max_results", "int", "Max results to return", required=False, default=5),
            ],
            returns="list[SearchResult]",
        )
        registry.register(schema, self.search)


if __name__ == "__main__":
    from src.tools.registry import ToolRegistry

    print("=== Web Search Tool Demo ===\n")

    tool = WebSearchTool()
    registry = ToolRegistry()
    tool.register(registry)

    result = registry.execute("web_search", agent_id="researcher", query="flask authentication")
    if result.success:
        print("Search results for 'flask authentication':")
        for sr in result.output:
            print(f"  [{sr.relevance:.1f}] {sr.title}")
            print(f"       {sr.url}")
            print(f"       {sr.snippet}\n")

    result2 = registry.execute("web_search", agent_id="researcher", query="quantum computing basics")
    if result2.success:
        print("Search results for 'quantum computing basics':")
        for sr in result2.output:
            print(f"  [{sr.relevance:.1f}] {sr.title}")
