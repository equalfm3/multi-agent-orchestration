"""Code generation specialist agent.

Handles tasks that require writing, modifying, or analyzing code.
Uses the code execution tool for validation and the file I/O tool
for reading/writing source files. Produces code artifacts and
shares implementation knowledge.
"""

from __future__ import annotations

from typing import Any

from src.agents.base_agent import AgentCapability, BaseAgent, TaskResult
from src.communication.protocol import MessageBus
from src.logging.trace import ExecutionTrace
from src.memory.shared_memory import SharedMemory
from src.tools.registry import ToolRegistry


class CoderAgent(BaseAgent):
    """Specialist agent for code generation and modification.

    Capabilities include writing new code, modifying existing files,
    running code for validation, and explaining code structure.
    Uses sandboxed execution to verify generated code compiles and
    runs correctly.
    """

    DEFAULT_CAPABILITIES = [
        AgentCapability("code_generation", "Generate new code from specifications", 0.9),
        AgentCapability("code_modification", "Modify existing code files", 0.85),
        AgentCapability("code_validation", "Validate code syntax and execution", 0.9),
        AgentCapability("code_explanation", "Explain code structure and logic", 0.8),
    ]

    def __init__(
        self,
        agent_id: str = "coder",
        name: str = "Coder Agent",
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
        """Process a coding task.

        Supports task types: 'generate', 'modify', 'validate', 'explain'.
        Falls back to code generation for unrecognized types.

        Args:
            task: Task dict with 'description' and optional 'type',
                  'language', 'specification', 'code' keys.

        Returns:
            TaskResult with generated code or analysis.
        """
        task_type = task.get("type", "generate")
        description = task.get("description", "")

        if task_type == "generate":
            return self._generate_code(task)
        elif task_type == "validate":
            return self._validate_code(task)
        elif task_type == "explain":
            return self._explain_code(task)
        else:
            return self._generate_code(task)

    def _generate_code(self, task: dict[str, Any]) -> TaskResult:
        """Generate code based on a specification.

        Produces a code template based on the task description and
        language. Validates the output if a code execution tool is
        available.

        Args:
            task: Task with 'description', 'language', 'specification'.

        Returns:
            TaskResult with generated code.
        """
        language = task.get("language", "python")
        spec = task.get("specification", task.get("description", ""))

        code = self._build_code_template(spec, language)

        if self._tools:
            validation = self.use_tool("code_exec", code=code)
            if not validation.success:
                self.write_memory("last_error", validation.error, namespace=self.agent_id)

        artifacts = []
        filename = task.get("filename", "generated_code.py")
        if self._tools:
            write_result = self.use_tool("file_write", path=filename, content=code)
            if write_result.success:
                artifacts.append(filename)

        self.write_memory("last_generated", {"file": filename, "language": language})

        return TaskResult(success=True, output=code, artifacts=artifacts, tool_calls=2)

    def _validate_code(self, task: dict[str, Any]) -> TaskResult:
        """Validate code by executing it in the sandbox.

        Args:
            task: Task with 'code' key containing source code.

        Returns:
            TaskResult with validation status.
        """
        code = task.get("code", "")
        if not code:
            return TaskResult(success=False, error="No code provided for validation")

        if self._tools:
            result = self.use_tool("code_exec", code=code)
            return TaskResult(
                success=result.success,
                output={"stdout": result.output.stdout if result.success else "", "valid": result.success},
                error=result.error if not result.success else None,
                tool_calls=1,
            )

        import ast
        try:
            ast.parse(code)
            return TaskResult(success=True, output={"valid": True, "method": "ast_parse"})
        except SyntaxError as e:
            return TaskResult(success=False, error=f"Syntax error: {e}")

    def _explain_code(self, task: dict[str, Any]) -> TaskResult:
        """Analyze and explain code structure.

        Args:
            task: Task with 'code' key.

        Returns:
            TaskResult with structural analysis.
        """
        import ast

        code = task.get("code", "")
        if not code:
            return TaskResult(success=False, error="No code provided")

        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return TaskResult(success=False, error=f"Cannot parse: {e}")

        functions = [node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)]
        classes = [node.name for node in ast.walk(tree) if isinstance(node, ast.ClassDef)]
        imports = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imports.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                imports.append(node.module)

        analysis = {
            "functions": functions,
            "classes": classes,
            "imports": imports,
            "line_count": len(code.splitlines()),
        }
        return TaskResult(success=True, output=analysis)

    def _build_code_template(self, spec: str, language: str) -> str:
        """Build a code template from a specification string.

        Args:
            spec: Natural language specification.
            language: Target programming language.

        Returns:
            Generated code string.
        """
        words = spec.lower().split()
        func_name = "_".join(words[:3]) if len(words) >= 3 else "generated_function"
        func_name = "".join(c if c.isalnum() or c == "_" else "" for c in func_name)

        return (
            f'"""{spec}"""\n\n'
            f"from __future__ import annotations\n\n\n"
            f"def {func_name}(data: dict) -> dict:\n"
            f'    """Process data according to specification.\n\n'
            f"    Args:\n"
            f"        data: Input data dictionary.\n\n"
            f"    Returns:\n"
            f"        Processed result dictionary.\n"
            f'    """\n'
            f"    result = {{'status': 'processed', 'input_keys': list(data.keys())}}\n"
            f"    return result\n\n\n"
            f'if __name__ == "__main__":\n'
            f"    sample = {{'key': 'value'}}\n"
            f"    print({func_name}(sample))\n"
        )


if __name__ == "__main__":
    from src.memory.shared_memory import SharedMemory
    from src.logging.trace import ExecutionTrace

    print("=== Coder Agent Demo ===\n")

    memory = SharedMemory()
    trace = ExecutionTrace()
    agent = CoderAgent(shared_memory=memory, trace=trace)

    print(f"Agent: {agent.name}")
    print(f"Capabilities: {[c.name for c in agent.capabilities]}\n")

    result = agent.run({
        "description": "Create user authentication handler",
        "type": "generate",
        "language": "python",
    })
    print(f"Generated code:\n{result.output}\n")

    code = "def add(a, b):\n    return a + b\n\nclass Calculator:\n    pass\n"
    result = agent.run({"type": "explain", "code": code})
    print(f"Code analysis: {result.output}")

    result = agent.run({"type": "validate", "code": "x = 1 + 2"})
    print(f"Validation: {result.output}")
