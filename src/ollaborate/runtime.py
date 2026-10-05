"""Optional run supervision; no background services or remote dependencies."""
from __future__ import annotations

import asyncio
import copy
import inspect
import json
import sqlite3
from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TypeVar
from uuid import uuid4

from .events import Event, EventHandler

R = TypeVar("R")


class ApprovalDenied(PermissionError):
    """A tool was refused before invocation."""


class BudgetExceeded(RuntimeError):
    """The run exhausted its model or tool budget."""


@dataclass(frozen=True, slots=True)
class ToolRequest:
    run_id: str
    agent: str
    tool: str
    arguments: dict[str, Any]


ApprovalHandler = Callable[[ToolRequest], bool | Awaitable[bool]]


@dataclass(frozen=True, slots=True)
class RunLimits:
    max_model_calls: int = 40
    max_tool_calls: int = 100
    timeout_seconds: float | None = None

    def __post_init__(self) -> None:
        if self.max_model_calls < 1 or self.max_tool_calls < 0:
            raise ValueError("Model budget must be positive; tool budget must be nonnegative")
        if self.timeout_seconds is not None and self.timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be positive")


@dataclass(slots=True)
class RunState:
    run_id: str
    status: str = "pending"
    model_calls: int = 0
    tool_calls: int = 0
    output: str | None = None
    error: str | None = None
    updated: str = ""


class SQLiteRunStore:
    """Persist run metadata and event history on the local filesystem."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute("CREATE TABLE IF NOT EXISTS runs (id TEXT PRIMARY KEY, state TEXT)")
            conn.execute(
                "CREATE TABLE IF NOT EXISTS events "
                "(sequence INTEGER PRIMARY KEY, run_id TEXT, event TEXT)"
            )

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def save(self, state: RunState, event: Event | None = None) -> None:
        with self._connect() as conn:
            conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?, ?)",
                (state.run_id, json.dumps(asdict(state))),
            )
            if event is not None:
                payload = asdict(event)
                payload["timestamp"] = event.timestamp.isoformat()
                conn.execute(
                    "INSERT INTO events(run_id, event) VALUES (?, ?)",
                    (state.run_id, json.dumps(payload, default=str)),
                )

    def get(self, run_id: str) -> RunState | None:
        with self._connect() as conn:
            row = conn.execute("SELECT state FROM runs WHERE id=?", (run_id,)).fetchone()
        return RunState(**json.loads(row[0])) if row else None

    def events(self, run_id: str) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT event FROM events WHERE run_id=? ORDER BY sequence", (run_id,)
            ).fetchall()
        return [json.loads(row[0]) for row in rows]


active_run: ContextVar[Run | None] = ContextVar("ollaborate_run", default=None)


@dataclass
class Run:
    """Supervise one agent or team operation, optionally with durable audit history.

    Supply a zero-argument async factory to execute(). Tool approval defaults to
    denying every tool; pass an explicit approval handler to enable tools.
    """

    limits: RunLimits = field(default_factory=RunLimits)
    approve: ApprovalHandler | None = None
    on_event: EventHandler | None = None
    store: SQLiteRunStore | None = None
    state: RunState = field(default_factory=lambda: RunState(uuid4().hex))
    _task: asyncio.Task[Any] | None = field(default=None, init=False, repr=False)
    _approval_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False, repr=False)

    @property
    def run_id(self) -> str:
        return self.state.run_id

    def emit(self, event: Event) -> None:
        event = Event(event.kind, event.agent, event.data, event.timestamp, self.run_id)
        self.state.updated = datetime.now(timezone.utc).isoformat()
        if self.store:
            self.store.save(self.state, event)
        if self.on_event:
            self.on_event(event)

    def _status(self, status: str) -> None:
        self.state.status = status
        self.emit(Event("run_state", "", {"status": status}))

    def model_call(self) -> None:
        if self.state.model_calls >= self.limits.max_model_calls:
            raise BudgetExceeded("Run exceeded max_model_calls")
        self.state.model_calls += 1
        self.emit(Event("model_call", "", {"count": self.state.model_calls}))

    async def authorize(self, agent: str, tool: str, arguments: dict[str, Any]) -> None:
        async with self._approval_lock:
            if self.state.tool_calls >= self.limits.max_tool_calls:
                raise BudgetExceeded("Run exceeded max_tool_calls")
            request = ToolRequest(self.run_id, agent, tool, copy.deepcopy(arguments))
            self._status("waiting_approval")
            self.emit(Event("approval_requested", agent, {"tool": tool}))
            try:
                decision = self.approve(request) if self.approve else False
                if inspect.isawaitable(decision):
                    decision = await decision
                if decision is not True:
                    self.emit(Event("approval_denied", agent, {"tool": tool}))
                    raise ApprovalDenied(f"Tool denied: {tool}")
                self.state.tool_calls += 1
                self.emit(Event("approval_granted", agent, {"tool": tool}))
            finally:
                self._status("running")

    def cancel(self) -> bool:
        """Request asyncio cancellation of the active operation."""
        return self._task.cancel() if self._task else False

    async def execute(self, operation: Callable[[], Awaitable[R]]) -> R:
        if self.state.status != "pending":
            raise RuntimeError("A Run is single-use; create a new Run for another operation")
        if active_run.get() is not None:
            raise RuntimeError("Nested supervised runs are not supported")
        token = active_run.set(self)
        self._status("running")
        try:
            async def invoke() -> R:
                return await operation()

            task = asyncio.create_task(invoke())
            self._task = task
            result = await asyncio.wait_for(task, timeout=self.limits.timeout_seconds)
            self.state.output = str(getattr(result, "output", result))
            self._status("completed")
            return result
        except asyncio.CancelledError:
            self._status("cancelled")
            raise
        except asyncio.TimeoutError:
            self.state.error = "Run timed out"
            self._status("timed_out")
            raise
        except Exception as exc:
            self.state.error = str(exc)
            self._status("failed")
            raise
        finally:
            self._task = None
            active_run.reset(token)
