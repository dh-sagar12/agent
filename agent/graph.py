from __future__ import annotations

import os

from langchain_core.messages import (
    AIMessage,
    HumanMessage,
    SystemMessage,
)
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph

from .budget import BudgetEnforcer, BudgetExceeded
from .nodes import make_nodes
from .prompts import system_prompt
from .state import AgentState, RunResult
from .tools import TOOLS

RECURSION_LIMIT = 60


def build_graph(enforcer: BudgetEnforcer, llm):
    """Compile the StateGraph for one run."""
    n = make_nodes(
        enforcer=enforcer,
        llm=llm,
    )
    g = StateGraph(AgentState)

    g.add_node("agent", n["agent"])
    g.add_node("tools", n["tools"])
    g.add_node("reflect", n["reflect"])
    g.add_node("finalize", n["finalize"])

    g.add_edge(START, "agent")
    g.add_conditional_edges(
        "agent", n["route_after_agent"], {"tools": "tools", "finalize": "finalize"}
    )
    g.add_edge("tools", "reflect")
    g.add_conditional_edges(
        "reflect",
        n["route_after_reflect"],
        {
            "agent": "agent",
            "finalize": "finalize",
        },
    )
    g.add_edge("finalize", END)
    return g.compile()


def _build_llm(model: str):
    """Construct the ChatOpenAI client bound to our three tools."""
    llm = ChatOpenAI(model=model, temperature=0)
    return llm.bind_tools(TOOLS)


def run_task(
    task: str,
    *,
    max_calls: int = 10,
    max_cost_usd: float = 0.20,
    model: str | None = None,
    verbose: bool = True,
    on_step=None,
) -> RunResult:
    model = model or os.environ.get("OPENAI_MODEL", "gpt-4o-mini")
    enforcer = BudgetEnforcer(
        max_calls=max_calls, max_cost_usd=max_cost_usd, model=model
    )
    llm = _build_llm(model)
    graph = build_graph(enforcer, llm)

    init_state: AgentState = {
        "messages": [
            SystemMessage(content=system_prompt(max_calls, max_cost_usd)),
            HumanMessage(content=f"TASK: {task}"),
        ],
        "task": task,
        "steps": [],
        "action_history": [],
        "replan_count": 0,
        "status": "running",
        "final_answer": "",
    }

    last_state: AgentState = init_state
    stop_reason = ""
    status = "running"
    emitted = 0  # cursor into the cumulative steps list

    def _emit(snapshot: AgentState) -> None:
        nonlocal emitted
        steps = snapshot.get("steps", [])
        for line in steps[emitted:]:
            if verbose:
                print(line)
            if on_step is not None:
                on_step(
                    line,
                    {
                        "calls": enforcer.calls,
                        "cost": enforcer.cost_usd,
                        "max_calls": enforcer.max_calls,
                        "max_cost": enforcer.max_cost_usd,
                        "replans": snapshot.get("replan_count", 0),
                    },
                )
        emitted = len(steps)

    try:
        for snapshot in graph.stream(
            init_state,
            stream_mode="values",
            config={"recursion_limit": RECURSION_LIMIT},
        ):
            last_state = snapshot
            _emit(snapshot)
        status = last_state.get("status", "completed")
    except BudgetExceeded as exc:
        # Hard guard fired inside the agent node: clean, immediate stop.
        status = "budget_exceeded"
        stop_reason = exc.reason
        if verbose:
            print(f"  !! BUDGET ENFORCED: {exc.reason}")
    except (
        Exception
    ) as exc:  # noqa: BLE001 - record unexpected failures, don't crash the suite
        status = "error"
        stop_reason = f"{type(exc).__name__}: {exc}"
        if verbose:
            print(f"  !! ERROR: {stop_reason}")

    if status == "budget_exceeded" and not stop_reason:
        stop_reason = "Budget limit reached (graceful stop before next LLM call)."

    final_answer = last_state.get("final_answer", "") or _last_answer(last_state)

    return RunResult(
        task=task,
        status=status,
        final_answer=final_answer,
        calls_used=enforcer.calls,
        cost_usd=enforcer.cost_usd,
        replan_count=last_state.get("replan_count", 0),
        stop_reason=stop_reason,
        steps=last_state.get("steps", []),
    )


def _last_answer(state: AgentState) -> str:
    """Best-effort final text if the graph stopped before finalize ran."""
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage) and not getattr(m, "tool_calls", None):
            return m.content or ""
    return "(no final answer; stopped mid-task)"
