"""Ollaborate: small, typed multi-agent orchestration for Ollama."""

from .agent import Agent
from .events import Event, EventHandler
from .runtime import ApprovalDenied, BudgetExceeded, Run, RunLimits, SQLiteRunStore, ToolRequest
from .team import RunResult, Team

__all__ = [
    "Agent", "Event", "EventHandler", "RunResult", "Team", "Run", "RunLimits",
    "SQLiteRunStore", "ToolRequest", "ApprovalDenied", "BudgetExceeded",
]
__version__ = "0.2.0"
