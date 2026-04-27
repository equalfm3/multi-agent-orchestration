"""Tool registry for agent capabilities.

Manages the set of tools available to agents. Each tool has a schema
describing its inputs and outputs, an execution function, and access
control metadata. Agents request tools by name; the registry validates
inputs and dispatches execution.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class ToolParameter:
    """Schema for a single tool parameter.

    Attributes:
        name: Parameter name.
        param_type: Expected type as a string (e.g., 'str', 'int').
        description: What this parameter does.
        required: Whether the parameter must be provided.
        default: Default value if not required.
    """

    name: str
    param_type: str
    description: str
    required: bool = True
    default: Any = None


@dataclass
class ToolSchema:
    """Full schema for a registered tool.

    Attributes:
        name: Unique tool identifier.
        description: What the tool does.
        parameters: List of parameter schemas.
        returns: Description of the return value.
        allowed_agents: Agent IDs allowed to use this tool; empty means all.
    """

    name: str
    description: str
    parameters: list[ToolParameter] = field(default_factory=list)
    returns: str = "Any"
    allowed_agents: list[str] = field(default_factory=list)


@dataclass
class ToolResult:
    """Result of a tool execution.

    Attributes:
        tool_name: Which tool was executed.
        success: Whether execution succeeded.
        output: The tool's return value.
        error: Error message if execution failed.
        duration_ms: Execution time in milliseconds.
    """

    tool_name: str
    success: bool
    output: Any = None
    error: str | None = None
    duration_ms: float = 0.0


class ToolRegistry:
    """Central registry for all tools available to agents.

    Tools are registered with a schema and an execution function.
    The registry validates inputs against the schema before dispatching,
    and tracks execution history for monitoring.
    """

    def __init__(self) -> None:
        self._tools: dict[str, tuple[ToolSchema, Callable[..., Any]]] = {}
        self._execution_log: list[ToolResult] = []

    def register(self, schema: ToolSchema, handler: Callable[..., Any]) -> None:
        """Register a tool with its schema and handler.

        Args:
            schema: The tool's parameter and access schema.
            handler: Function to call when the tool is invoked.

        Raises:
            ValueError: If a tool with this name is already registered.
        """
        if schema.name in self._tools:
            raise ValueError(f"Tool '{schema.name}' is already registered")
        self._tools[schema.name] = (schema, handler)

    def unregister(self, name: str) -> bool:
        """Remove a tool from the registry.

        Args:
            name: The tool name to remove.

        Returns:
            True if the tool was found and removed.
        """
        return self._tools.pop(name, None) is not None

    def execute(self, tool_name: str, agent_id: str, **kwargs: Any) -> ToolResult:
        """Execute a tool by name with the given arguments.

        Validates that the tool exists, the agent has access, and all
        required parameters are provided. Measures execution time.

        Args:
            tool_name: Name of the tool to execute.
            agent_id: ID of the requesting agent.
            **kwargs: Tool arguments.

        Returns:
            ToolResult with output or error information.
        """
        if tool_name not in self._tools:
            result = ToolResult(tool_name=tool_name, success=False, error=f"Unknown tool: {tool_name}")
            self._execution_log.append(result)
            return result

        schema, handler = self._tools[tool_name]

        if schema.allowed_agents and agent_id not in schema.allowed_agents:
            result = ToolResult(
                tool_name=tool_name, success=False,
                error=f"Agent '{agent_id}' not authorized for tool '{tool_name}'",
            )
            self._execution_log.append(result)
            return result

        for param in schema.parameters:
            if param.required and param.name not in kwargs:
                result = ToolResult(
                    tool_name=tool_name, success=False,
                    error=f"Missing required parameter: {param.name}",
                )
                self._execution_log.append(result)
                return result

        start = time.time()
        try:
            output = handler(**kwargs)
            duration = (time.time() - start) * 1000
            result = ToolResult(tool_name=tool_name, success=True, output=output, duration_ms=duration)
        except Exception as exc:
            duration = (time.time() - start) * 1000
            result = ToolResult(
                tool_name=tool_name, success=False,
                error=str(exc), duration_ms=duration,
            )

        self._execution_log.append(result)
        return result

    def list_tools(self, agent_id: str | None = None) -> list[ToolSchema]:
        """List available tools, optionally filtered by agent access.

        Args:
            agent_id: If provided, only return tools this agent can use.

        Returns:
            List of tool schemas.
        """
        schemas = [schema for schema, _ in self._tools.values()]
        if agent_id:
            schemas = [
                s for s in schemas
                if not s.allowed_agents or agent_id in s.allowed_agents
            ]
        return schemas

    def get_schema(self, tool_name: str) -> ToolSchema | None:
        """Get the schema for a specific tool.

        Args:
            tool_name: The tool to look up.

        Returns:
            The ToolSchema, or None if not found.
        """
        entry = self._tools.get(tool_name)
        return entry[0] if entry else None

    @property
    def execution_history(self) -> list[ToolResult]:
        """Full log of tool executions."""
        return list(self._execution_log)


if __name__ == "__main__":
    registry = ToolRegistry()

    print("=== Tool Registry Demo ===\n")

    calc_schema = ToolSchema(
        name="calculator",
        description="Evaluate a math expression",
        parameters=[ToolParameter("expression", "str", "Math expression to evaluate", required=True)],
        returns="float",
    )
    registry.register(calc_schema, lambda expression: eval(expression))  # noqa: S307

    search_schema = ToolSchema(
        name="search",
        description="Search for information",
        parameters=[
            ToolParameter("query", "str", "Search query", required=True),
            ToolParameter("max_results", "int", "Max results", required=False, default=5),
        ],
        returns="list[str]",
        allowed_agents=["researcher"],
    )
    registry.register(search_schema, lambda query, max_results=5: [f"Result for '{query}' #{i}" for i in range(max_results)])

    result = registry.execute("calculator", agent_id="coder", expression="2 ** 10")
    print(f"Calculator: {result.output} (took {result.duration_ms:.1f}ms)")

    result = registry.execute("search", agent_id="researcher", query="Flask auth")
    print(f"Search: {result.output}")

    result = registry.execute("search", agent_id="coder", query="test")
    print(f"Unauthorized: {result.error}")

    print(f"\nAvailable tools for researcher: {[t.name for t in registry.list_tools('researcher')]}")
    print(f"Available tools for coder: {[t.name for t in registry.list_tools('coder')]}")
