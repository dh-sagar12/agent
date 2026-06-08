
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import BaseMessage
from langgraph.graph.message import add_messages

RunStatus = Literal["running", "completed", "budget_exceeded", "gave_up", "error"]


def extend_steps(left: list[str], right: list[str]) -> list[str]:
    """Reducer that concatenates step-log lists across node updates."""
    return (left or []) + (right or [])


class AgentState(TypedDict, total=False):
    """Shared state passed between graph nodes."""

    # Conversation history (system + human + AI + tool messages). The reducer
    # appends new messages returned by a node instead of replacing the list.
    messages: Annotated[list[BaseMessage], add_messages]

    # The natural-language task the agent is solving.
    task: str

    # Human-readable trace lines, one per meaningful event (for reporting).
    steps: Annotated[list[str], extend_steps]

    # Loop-detection bookkeeping: signatures of recent tool actions.
    action_history: list[str]

    # Number of times the reflect node forced a replan.
    replan_count: int

    # Terminal outcome and final answer once the run ends.
    status: RunStatus
    final_answer: str


@dataclass
class RunResult:
    task: str
    status: RunStatus
    final_answer: str = ""
    calls_used: int = 0
    cost_usd: float = 0.0
    replan_count: int = 0
    stop_reason: str = ""
    steps: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)
