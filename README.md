# Ollaborate

**Multi-agent orchestration for Ollama, without the framework tax.**

Ollaborate gives local models a clean team API: define specialists, choose a proven collaboration pattern, and run. No cloud keys, YAML maze, graph DSL, or hidden global state.

```bash
pip install ollaborate
ollama pull qwen3:8b
```

```python
import asyncio
from ollaborate import Agent, Team


async def main():
    researcher = Agent("Curie", "evidence-focused researcher")
    skeptic = Agent("Feynman", "skeptical reviewer")
    editor = Agent("Sagan", "clear technical editor")

    result = await Team(researcher, skeptic, editor).panel(
        "Can a Mars settlement manufacture its own rocket propellant?",
        synthesizer=editor,
    )
    print(result.output)


asyncio.run(main())
```

## Why Ollaborate?

- **Small API:** `Agent` and `Team` are enough to begin.
- **Useful patterns:** concurrent panels, sequential pipelines, bounded debates, and supervisor routing.
- **Native Ollama:** tools and JSON-schema structured outputs use Ollama directly.
- **Inspectable:** every contribution is returned; lifecycle events support logging and UIs.
- **Safe by construction:** tool loops and debates are bounded.
- **Hackable:** ordinary Python, callable tools, and dependency injection for testing.

## Patterns

```python
await team.pipeline(task)  # A → B → C
await team.panel(task, synthesizer=editor)  # A + B → editor
await team.debate(task, rounds=2, judge=editor)  # bounded critique → verdict
await team.route(task, router=dispatcher)  # choose one specialist
```

Every run returns a `RunResult` with `.output` and `.contributions`.

## Tools

Pass ordinary typed Python functions. Ollama derives their tool schemas from signatures and docstrings.

```python
def weather(city: str) -> str:
    """Return the current weather for a city."""
    return "12 C and raining"


analyst = Agent("Analyst", "travel analyst", tools=[weather])
```

Treat model-requested tool arguments as untrusted input. Keep dangerous tools sandboxed and require human approval where appropriate.

## Structured outputs

```python
from pydantic import BaseModel


class Finding(BaseModel):
    claim: str
    confidence: float


finding = await researcher.run("Assess the claim", output_type=Finding)
```

## Observability

```python
team = Team(researcher, skeptic, on_event=lambda event: print(event.kind, event.agent))
```

Events include agent starts/ends, tool calls/results, and errors. Do not log secrets returned by tools.

## Supervised runs (0.2)

Wrap any existing agent or team operation in an optional `Run`. Each run has a
unique ID, shared model/tool budgets, cancellation, an optional timeout, and
events that can drive an application progress display. SQLite persistence needs
no additional package or service.

```python
from ollaborate import Run, RunLimits, SQLiteRunStore

run = Run(
    store=SQLiteRunStore("./runs.sqlite3"),
    limits=RunLimits(max_model_calls=20, max_tool_calls=10, timeout_seconds=120),
    on_event=lambda event: print(event.run_id, event.kind, event.data),
)
result = await run.execute(lambda: team.pipeline("Prepare a local report"))
print(run.run_id, run.state.status, result.output)
```

Supervised runs deny tools by default. Supply an approval callback that returns
exactly `True` to allow a requested call. It can be async and wait for an
application approval card; the run reports `waiting_approval` until it resolves.
Returning `False` or omitting the callback prevents execution and fails the run
with `ApprovalDenied`. The callback receives a `ToolRequest` containing the run
ID, agent, tool name, and a copy of its arguments. It can enforce an allowlist,
validate paths, or consult a user. Unsupervised agents retain their existing tool
behavior.

```python
async def approve(request):
    return request.tool == "lookup_local_record"  # Application policy

run = Run(approve=approve)
result = await run.execute(lambda: agent.run("Look up the record"))
```

Start `run.execute(...)` with `asyncio.create_task` for background work within
your application process; call `run.cancel()` to cancel it. Cancellation and
timeouts interrupt async operations at await points. Synchronous tools run on
the event-loop thread and cannot be forcibly interrupted; use async tools for
long operations. Already performed side effects are not rolled back.

`store.get(run.run_id)` and `store.events(run.run_id)` read persisted state and
history, including after a process restart. States are `pending`, `running`,
`waiting_approval`, `completed`, `failed`, `cancelled`, and `timed_out`. A Run is
single-use. Persistence currently records metadata, results, and events; it
does not resume interrupted execution. A crash can leave a stored run marked
`running` or `waiting_approval`; applications must treat these as interrupted
after confirming the owning process has stopped. There is no automatic tool
replay. Checkpoint/resume, durable approval decisions, scheduling, memory, and
MCP adapters remain future milestones.

Events may include prompts, arguments, and tool results. Store the database in
a private local directory and redact sensitive data in application callbacks
where appropriate. Approval hooks are application policy, not an OS sandbox.
No Pizza Bot or Odysseus source code is embedded in this library.

## Development

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\\Scripts\\activate
pip install -e ".[dev]"
ruff check .
pytest
python -m build
```

## Status

Ollaborate is alpha software. The public API is intentionally small, but may evolve before 1.0.

## License

MIT. Ollaborate is an independent project and is not affiliated with Ollama.

