# Multi-Agent Orchestration System

Framework for orchestrating multiple specialized AI agents: a planner agent decomposes tasks, delegates to specialist agents (coder, researcher, reviewer), with shared memory, tool use, and human-in-the-loop checkpoints.

## What This Covers

- Planner agent: task decomposition and delegation
- Specialist agents: coder, researcher, reviewer, data analyst
- Shared memory: conversation history + knowledge base
- Tool use: web search, code execution, file I/O, API calls
- Inter-agent communication protocol
- Human-in-the-loop approval gates
- Execution trace logging and replay

## Structure

```
├── src/
│   ├── orchestrator/
│   │   ├── planner.py         # Task decomposition & planning
│   │   ├── dispatcher.py      # Agent dispatch & routing
│   │   └── monitor.py         # Execution monitoring
│   ├── agents/
│   │   ├── base_agent.py      # Base agent interface
│   │   ├── coder.py           # Code generation agent
│   │   ├── researcher.py      # Research & information agent
│   │   ├── reviewer.py        # Code review agent
│   │   └── analyst.py         # Data analysis agent
│   ├── memory/
│   │   ├── shared_memory.py   # Shared state across agents
│   │   └── knowledge_base.py  # Persistent knowledge store
│   ├── tools/
│   │   ├── registry.py        # Tool registry
│   │   ├── web_search.py      # Web search tool
│   │   ├── code_exec.py       # Sandboxed code execution
│   │   └── file_io.py         # File operations
│   ├── communication/
│   │   └── protocol.py        # Inter-agent messaging
│   └── logging/
│       └── trace.py           # Execution trace & replay
├── examples/
│   ├── build_feature.py       # Multi-agent feature building
│   └── research_report.py     # Multi-agent research task
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt
export OPENAI_API_KEY=your-key  # or configure local model
python examples/build_feature.py --task "Add user authentication to the Flask app in sandbox/"
```
