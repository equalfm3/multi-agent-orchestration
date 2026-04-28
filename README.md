# Multi-Agent Orchestration System

Framework for orchestrating multiple specialized AI agents that collaborate to solve complex tasks through planning, delegation, shared memory, and human-in-the-loop approval gates.

## Theory & Background

### Why Multi-Agent Systems?

A single monolithic agent struggles with complex tasks that require diverse expertise. Consider building a software feature: you need someone to research best practices, someone to write code, and someone to review it. Forcing one agent to context-switch between these roles leads to shallow work and compounding errors.

Multi-agent orchestration solves this by decomposing tasks into subtasks and routing each to a specialist. A planner agent reasons about *what* needs to happen and *in what order*, while specialist agents (coder, researcher, reviewer, analyst) focus on *how* to execute their piece. Coordination happens through shared memory (a blackboard where agents read and write state) and a typed message bus (for direct agent-to-agent communication).

The key insight is that **task decomposition is itself a planning problem**. The planner must identify dependencies between subtasks, assign the right agent type to each, and handle failures gracefully — all while keeping a human in the loop for high-risk decisions.

### System Architecture

```mermaid
flowchart TD
    User[User / External Request] --> Planner

    subgraph Orchestrator
        Planner[Planner Agent] --> Dispatcher[Dispatcher]
        Dispatcher --> Monitor[Execution Monitor]
        Monitor --> Planner
    end

    subgraph Agents
        Dispatcher --> Coder[Coder Agent]
        Dispatcher --> Researcher[Researcher Agent]
        Dispatcher --> Reviewer[Reviewer Agent]
        Dispatcher --> Analyst[Analyst Agent]
    end

    subgraph Infrastructure
        Memory[Shared Memory]
        KB[Knowledge Base]
        Bus[Message Bus]
        Tools[Tool Registry]
        Trace[Execution Trace]
    end

    Coder <--> Memory
    Researcher <--> Memory
    Reviewer <--> Memory
    Analyst <--> Memory
    Coder <--> Tools
    Researcher <--> Tools
    Coder <--> Bus
    Researcher <--> Bus
    Reviewer <--> Bus
    Monitor --> Trace
```

### Task Decomposition and Planning

The planner uses template matching and keyword analysis to break a high-level goal into an ordered sequence of subtasks. Each subtask specifies which agent type should handle it and what its dependencies are.

For a goal like "Build user authentication with JWT tokens," the planner applies the `build_feature` template:

1. **Research** — a researcher agent investigates best practices
2. **Implement** — a coder agent writes the code, depending on research output
3. **Review** — a reviewer agent audits the implementation

Dependencies form a directed acyclic graph (DAG). The dispatcher only releases a subtask for execution once all its predecessors are complete.

```mermaid
sequenceDiagram
    participant U as User
    participant P as Planner
    participant D as Dispatcher
    participant R as Researcher
    participant C as Coder
    participant V as Reviewer
    participant M as Monitor

    U->>P: "Build JWT authentication"
    P->>P: Decompose into subtasks
    P->>D: ExecutionPlan (3 subtasks)
    D->>M: Register plan for monitoring

    D->>R: SubTask 1 — Research JWT patterns
    R-->>D: TaskResult (findings)
    D->>M: Update progress (33%)

    D->>C: SubTask 2 — Implement auth module
    C-->>D: TaskResult (code artifacts)
    D->>M: Update progress (66%)

    M->>U: Approval request (code review)
    U-->>M: Approved

    D->>V: SubTask 3 — Review implementation
    V-->>D: TaskResult (review findings)
    D->>M: Update progress (100%)
    M-->>U: Plan complete
```

### Task Lifecycle

Every subtask moves through a well-defined state machine. The dispatcher transitions tasks from `PENDING` to `READY` when dependencies are met, then to `IN_PROGRESS` when an agent picks it up. The monitor watches for stalls and can trigger retries or escalation.

```mermaid
stateDiagram-v2
    [*] --> PENDING: Task created
    PENDING --> READY: Dependencies satisfied
    READY --> IN_PROGRESS: Agent assigned
    IN_PROGRESS --> COMPLETED: Success
    IN_PROGRESS --> FAILED: Error
    FAILED --> READY: Retry
    PENDING --> BLOCKED: Approval denied
    BLOCKED --> PENDING: Approval granted
    COMPLETED --> [*]
```

### Execution Timeline

A typical multi-agent execution runs phases in sequence with some parallelism where dependencies allow. The planner front-loads research, then hands off to implementation, and finishes with review.

```mermaid
gantt
    title Multi-Agent Execution Timeline
    dateFormat X
    axisFormat %s

    section Planning
        Task decomposition    :0, 2
        Dependency analysis   :2, 3

    section Research
        Literature search     :3, 6
        Best practices review :6, 8

    section Implementation
        Code generation       :8, 14
        Tool invocations      :10, 13

    section Review
        Code audit            :14, 17
        Approval gate         :17, 18

    section Completion
        Result aggregation    :18, 19
```

### Mathematical Foundation

The dispatcher's agent selection can be modeled as a scheduling problem. Given a set of subtasks $T = \{t_1, t_2, \ldots, t_n\}$ with dependencies forming a DAG $G = (T, E)$, the goal is to minimize total makespan while respecting precedence constraints.

For each subtask $t_i$, let $d_i$ be its estimated duration and $a_i \in A$ be the assigned agent type. The earliest start time is:

```math
\text{start}(t_i) = \max_{(t_j, t_i) \in E} \left[ \text{start}(t_j) + d_j \right]
```

The total makespan is:

```math
\text{makespan} = \max_{t_i \in T} \left[ \text{start}(t_i) + d_i \right]
```

Plan progress is tracked as the fraction of completed subtasks weighted by estimated duration:

```math
\text{progress} = \frac{\sum_{t_i \in \text{completed}} d_i}{\sum_{t_i \in T} d_i}
```

The monitor uses a health scoring function that degrades as failures accumulate. If $f$ is the number of failed tasks and $n$ is the total, the health status transitions from "healthy" to "degraded" when $f > 0$ and to "critical" when $f > n/2$.

### Tradeoffs and Alternatives

**Sequential vs. parallel dispatch.** This implementation dispatches subtasks sequentially for simplicity. A production system would use async dispatch with a thread pool, enabling parallel execution of independent subtasks. The tradeoff is complexity: parallel dispatch requires careful handling of shared memory races and message ordering.

**Template-based vs. LLM-based planning.** The planner uses keyword matching and predefined templates for decomposition. An alternative is to use an LLM to generate plans dynamically, which handles novel tasks better but introduces latency and non-determinism. The template approach is predictable and fast, making it suitable for well-understood task categories.

**Shared memory vs. message-only coordination.** Agents coordinate through both shared memory (blackboard pattern) and direct messages. Pure message-passing (actor model) is cleaner but requires agents to explicitly request information. The blackboard pattern lets agents passively discover relevant state, which reduces coupling at the cost of potential stale reads.

**Auto-approval vs. human-in-the-loop.** The monitor auto-approves low and medium risk operations but pauses for high-risk ones. This balances autonomy with safety — most tasks proceed without human intervention, but destructive or sensitive operations require explicit approval.

### Key References

- Wooldridge, M., "An Introduction to MultiAgent Systems" (2009) — [Wiley](https://www.cs.ox.ac.uk/people/michael.wooldridge/pubs/imas/IMAS2e.html)
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models" (2023) — [arXiv](https://arxiv.org/abs/2210.03629)
- Park et al., "Generative Agents: Interactive Simulacra of Human Behavior" (2023) — [arXiv](https://arxiv.org/abs/2304.03442)
- Wu et al., "AutoGen: Enabling Next-Gen LLM Applications via Multi-Agent Conversation" (2023) — [arXiv](https://arxiv.org/abs/2308.08155)

## Real-World Applications

Multi-agent orchestration enables organizations to automate complex workflows that require multiple types of expertise working in coordination — something a single AI model cannot do reliably on its own.

| Industry | Use Case | Impact |
|----------|----------|--------|
| Software Engineering | Automated feature development with research, coding, and review agents | Reduces development cycle time by handling routine features end-to-end with human oversight only at approval gates |
| Financial Services | Multi-step compliance analysis where research agents gather regulations, analyst agents assess risk, and reviewer agents validate conclusions | Cuts compliance review time from days to hours while maintaining audit trails |
| Customer Support | Tiered support escalation where a triage agent classifies issues, specialist agents resolve domain-specific problems, and a QA agent verifies resolution quality | Handles 80% of support tickets autonomously, escalating only complex cases to humans |
| Healthcare IT | Clinical workflow automation where agents coordinate patient data retrieval, protocol matching, and documentation generation | Reduces administrative burden on clinicians by automating multi-step documentation workflows |
| DevOps | Incident response orchestration where a monitor agent detects issues, a diagnostics agent investigates root cause, and a remediation agent applies fixes with human approval | Shrinks mean-time-to-resolution by automating the investigation and triage phases of incident response |

## Project Structure

```
multi-agent-orchestration/
├── src/
│   ├── __init__.py
│   ├── orchestrator/
│   │   ├── __init__.py
│   │   ├── planner.py             # Task decomposition & execution plans
│   │   ├── dispatcher.py          # Agent dispatch & routing
│   │   └── monitor.py             # Execution monitoring & approval gates
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── base_agent.py          # Abstract agent interface
│   │   ├── coder.py               # Code generation agent
│   │   ├── researcher.py          # Research & information agent
│   │   ├── reviewer.py            # Code review agent
│   │   └── analyst.py             # Data analysis agent
│   ├── memory/
│   │   ├── __init__.py
│   │   ├── shared_memory.py       # Thread-safe shared state store
│   │   └── knowledge_base.py      # Persistent knowledge with tagging
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── registry.py            # Tool registry with schema validation
│   │   ├── web_search.py          # Web search tool
│   │   ├── code_exec.py           # Sandboxed code execution
│   │   └── file_io.py             # File operations
│   ├── communication/
│   │   ├── __init__.py
│   │   └── protocol.py            # Typed message bus & routing
│   └── logging/
│       ├── __init__.py
│       └── trace.py               # Execution trace & replay
├── examples/
│   ├── build_feature.py           # Multi-agent feature building demo
│   └── research_report.py         # Multi-agent research task demo
├── requirements.txt
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Run the feature-building example
python examples/build_feature.py --task "Add user authentication to the Flask app"

# Run the research report example
python examples/research_report.py --topic "Transformer architectures for time series"
```

## Implementation Details

### What makes this non-trivial

- **DAG-based dependency resolution**: The planner builds a dependency graph and the dispatcher only releases subtasks whose predecessors are all complete. `get_ready_tasks()` walks the DAG on each scheduling cycle, transitioning tasks from `PENDING` to `READY` when all upstream tasks are `COMPLETED`.

- **Thread-safe shared memory with watchers**: `SharedMemory` uses `threading.RLock` for concurrent access and supports watcher callbacks that fire on key changes. This enables reactive coordination — an agent can register a watcher on a key and be notified when another agent updates it, without polling.

- **Typed message bus with priority routing**: The `MessageBus` supports topic-based pub/sub with priority ordering. Messages carry typed payloads (`TASK_REQUEST`, `KNOWLEDGE_SHARE`, `APPROVAL_REQUEST`, etc.) and support reply chaining via `parent_id`, enabling structured conversations between agents.

- **Tool registry with access control**: Tools are registered with schemas that define required parameters and allowed agents. The registry validates inputs before dispatch and blocks unauthorized access — a researcher agent can use `web_search` but not `code_exec`, enforcing separation of concerns.

- **Full execution tracing with replay**: Every action (task assignment, tool call, memory write, approval decision) is recorded as a `TraceEvent` with causal links via `parent_event_id`. Traces serialize to JSON for debugging and can be replayed to reproduce execution paths.

- **Knowledge base with relevance scoring**: The `KnowledgeBase` stores facts with tags, TTL-based expiration, and access-frequency-based relevance scoring. Agents contribute knowledge during execution and query it for context in future tasks, enabling cross-task learning.
