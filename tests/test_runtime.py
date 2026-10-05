import asyncio
from types import SimpleNamespace

import pytest

from ollaborate import (
    Agent,
    ApprovalDenied,
    BudgetExceeded,
    Run,
    RunLimits,
    SQLiteRunStore,
    Team,
)


class Message:
    def __init__(self, content="", tool_calls=None):
        self.content = content
        self.tool_calls = tool_calls or []

    def model_dump(self, **kwargs):
        return {"role": "assistant", "content": self.content}


class Client:
    def __init__(self, messages):
        self.messages = iter(messages)
        self.calls = 0

    async def chat(self, **kwargs):
        self.calls += 1
        return SimpleNamespace(message=next(self.messages))


def tool_call(name, arguments=None):
    return SimpleNamespace(function=SimpleNamespace(name=name, arguments=arguments or {}))


async def test_persistent_pipeline(tmp_path):
    events = []
    store = SQLiteRunStore(tmp_path / "runs.sqlite3")
    run = Run(store=store, on_event=events.append)
    team = Team(Agent("A", "planner"), Agent("B", "writer"),
                client=Client([Message("plan"), Message("draft")]))
    result = await run.execute(lambda: team.pipeline("Write"))
    assert result.output == "draft"
    assert run.state.model_calls == 2
    reopened = SQLiteRunStore(tmp_path / "runs.sqlite3")
    assert reopened.get(run.run_id).status == "completed"
    assert reopened.get(run.run_id).output == "draft"
    assert all(event.run_id == run.run_id for event in events)
    assert reopened.events(run.run_id)[-1]["data"]["status"] == "completed"


async def test_default_denial_prevents_side_effect():
    effects = []

    def write():
        effects.append("write")

    agent = Agent("A", "writer", tools=[write])
    run = Run()
    with pytest.raises(ApprovalDenied):
        await run.execute(lambda: agent.run("write", client=Client([
            Message(tool_calls=[tool_call("write")])
        ])))
    assert effects == []
    assert run.state.status == "failed"


async def test_async_approval_waits_and_cannot_change_arguments():
    waiting = asyncio.Event()
    decision = asyncio.Event()
    effects = []

    async def approve(request):
        assert request.arguments == {"value": 7}
        request.arguments["value"] = 99
        waiting.set()
        await decision.wait()
        return True

    def write(value: int):
        effects.append(value)
        return "saved"

    run = Run(approve=approve)
    agent = Agent("A", "writer", tools=[write])
    task = asyncio.create_task(run.execute(lambda: agent.run("write", client=Client([
        Message(tool_calls=[tool_call("write", {"value": 7})]), Message("done")
    ]))))
    await waiting.wait()
    assert effects == [] and run.state.status == "waiting_approval"
    decision.set()
    assert await task == "done"
    assert effects == [7] and run.state.tool_calls == 1


async def test_shared_model_budget():
    client = Client([Message("one"), Message("two")])
    team = Team(Agent("A", "planner"), Agent("B", "writer"), client=client)
    run = Run(limits=RunLimits(max_model_calls=1))
    with pytest.raises(BudgetExceeded):
        await run.execute(lambda: team.pipeline("write"))
    assert client.calls == 1 and run.state.status == "failed"


async def test_tool_budget_checks_before_approval():
    decisions = []
    run = Run(limits=RunLimits(max_tool_calls=0), approve=lambda r: decisions.append(r))
    agent = Agent("A", "writer", tools=[lambda: None])
    with pytest.raises(BudgetExceeded):
        await run.execute(lambda: agent.run("write", client=Client([
            Message(tool_calls=[tool_call("<lambda>")])
        ])))
    assert decisions == []


async def test_cancel_waiting_approval():
    waiting = asyncio.Event()

    async def approve(request):
        waiting.set()
        await asyncio.Event().wait()
        return True

    def write():
        raise AssertionError("Cancelled tool must never execute")

    run = Run(approve=approve)
    task = asyncio.create_task(run.execute(lambda: Agent("A", "writer", tools=[write]).run(
        "write", client=Client([Message(tool_calls=[tool_call("write")])])
    )))
    await waiting.wait()
    assert run.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert run.state.status == "cancelled"


async def test_timeout_and_single_use():
    run = Run(limits=RunLimits(timeout_seconds=0.01))
    with pytest.raises(asyncio.TimeoutError):
        await run.execute(lambda: asyncio.sleep(10))
    assert run.state.status == "timed_out"
    with pytest.raises(RuntimeError, match="single-use"):
        await run.execute(lambda: asyncio.sleep(0))


async def test_panel_failure_cancels_sibling():
    started = asyncio.Event()
    stopped = asyncio.Event()

    class PanelClient:
        async def chat(self, **kwargs):
            if "slow" in kwargs["messages"][0]["content"]:
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    stopped.set()
            await started.wait()
            raise ValueError("model failed")

    run = Run()
    team = Team(Agent("slow", "worker"), Agent("fail", "worker"), client=PanelClient())
    with pytest.raises(ValueError, match="model failed"):
        await run.execute(lambda: team.panel("work"))
    assert stopped.is_set() and run.state.status == "failed"


def test_invalid_limits():
    with pytest.raises(ValueError):
        RunLimits(max_model_calls=0)
    with pytest.raises(ValueError):
        RunLimits(timeout_seconds=-1)


async def test_concurrent_runs_keep_separate_ids_and_budgets():
    events = [[], []]
    runs = [Run(on_event=events[i].append) for i in range(2)]

    async def perform(index):
        agent = Agent("same-name", "worker")
        return await runs[index].execute(lambda: agent.run(
            "work", client=Client([Message(str(index))])
        ))

    assert await asyncio.gather(perform(0), perform(1)) == ["0", "1"]
    assert runs[0].run_id != runs[1].run_id
    for index, run in enumerate(runs):
        assert run.state.model_calls == 1
        assert {event.run_id for event in events[index]} == {run.run_id}
