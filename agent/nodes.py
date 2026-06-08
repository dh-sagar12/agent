

from __future__ import annotations

import difflib
from typing import Callable

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from .budget import BudgetEnforcer
from .prompts import REPLAN_DIRECTIVE
from .state import AgentState
from .tools import TOOLS_BY_NAME
from .tools.base import ToolTimeout, format_error, run_with_timeout

TOOL_HARD_TIMEOUT_S = 30.0


def _action_signature(name: str, args: dict) -> str:
    return f"{name}:{sorted(args.items())}"


def make_nodes(enforcer: BudgetEnforcer, llm) -> dict[str, Callable]:

    def agent_node(state: AgentState) -> dict:
        enforcer.check()  # raises BudgetExceeded

        response: AIMessage = llm.invoke(state["messages"])

        usage = getattr(response, "usage_metadata", None) or {}
        in_tok = usage.get("input_tokens", 0)
        out_tok = usage.get("output_tokens", 0)
        if not in_tok and not out_tok:
            # Fallback if the provider omitted usage: rough 4 chars/token.
            in_tok = sum(len(str(m.content)) for m in state["messages"]) // 4
            out_tok = len(str(response.content)) // 4
        cost = enforcer.record_call(in_tok, out_tok)

        steps = [
            f"[LLM call {enforcer.calls}] +${cost:.4f} "
            f"(in={in_tok}, out={out_tok}) | {enforcer.status_line()}"
        ]
        thought = (response.content or "").strip()
        if thought:
            steps.append(f"  thought: {thought[:500]}")
        for tc in response.tool_calls or []:
            steps.append(f"  -> action: {tc['name']}({tc['args']})")

        return {
            "messages": [response],
            "steps": steps,
        }

    def tool_executor_node(state: AgentState) -> dict:
        last = state["messages"][-1]
        tool_calls = getattr(last, "tool_calls", None) or []

        tool_messages: list[ToolMessage] = []
        steps: list[str] = []
        history = list(state.get("action_history", []))

        for tc in tool_calls:
            name = tc["name"]
            args = tc.get("args", {}) or {}
            history.append(
                _action_signature(
                    name=name,
                    args=args,
                )
            )

            tool = TOOLS_BY_NAME.get(name)
            if tool is None:
                content = f"[dispatch ERROR] unknown tool {name!r}"
            else:
                try:
                    content = run_with_timeout(tool.invoke, TOOL_HARD_TIMEOUT_S, args)
                except ToolTimeout as exc:
                    content = format_error(name, exc)
                except Exception as exc:  # noqa: BLE001 - surface to the agent
                    content = format_error(name, exc)

            content = str(content)
            tool_messages.append(ToolMessage(content=content, tool_call_id=tc["id"]))
            steps.append(f"  <- observation [{name}]: {content[:400]}")

        return {
            "messages": tool_messages,
            "steps": steps,
            "action_history": history,
        }

    def reflect_node(state: AgentState) -> dict:
        """Programmatic 'Am I making progress?' check (no LLM call).

        Detects three flavours of "no progress": exact action repeats, repeated
        tool errors, and *semantic spinning* -- reworded calls that keep yielding
        near-identical observations (the classic infinite-loop trap).
        """
        history = state.get("action_history", [])
        messages = state["messages"]

        repeated_action = len(history) >= 2 and history[-1] == history[-2]

        # Signal 2 & 3: look at the two most recent tool observations.
        recent_tool_msgs = [m for m in messages if isinstance(m, ToolMessage)][-2:]

        repeated_error = len(recent_tool_msgs) == 2 and all(
            "ERROR" in str(m.content) for m in recent_tool_msgs
        )

        repeated_result = False
        if len(recent_tool_msgs) == 2:
            a, b = (str(m.content) for m in recent_tool_msgs)
            repeated_result = difflib.SequenceMatcher(None, a, b).ratio() >= 0.90

        stuck = repeated_action or repeated_error or repeated_result
        if not stuck:
            return {"steps": ["  reflect: progress OK, continuing"]}

        if repeated_action:
            reason = "repeated identical action"
        elif repeated_error:
            reason = "repeated tool errors"
        else:
            reason = "no new information (near-identical results)"

        return {
            "messages": [HumanMessage(content=REPLAN_DIRECTIVE)],
            "replan_count": state.get("replan_count", 0) + 1,
            "steps": [
                f"  reflect: NO PROGRESS ({reason}) -> injecting REPLAN directive"
            ],
        }

    def finalize_node(state: AgentState) -> dict:
        """Set terminal status and extract the final answer from state."""
        budget_hit = (
            enforcer.calls >= enforcer.max_calls
            or enforcer.cost_usd >= enforcer.max_cost_usd
        )
        last_ai = next(
            (m for m in reversed(state["messages"]) if isinstance(m, AIMessage)),
            None,
        )
        answer = (last_ai.content if last_ai else "") or ""

        if budget_hit and not (last_ai and not last_ai.tool_calls):
            status = "budget_exceeded"
            note = "Stopped: budget exhausted before a final answer was produced."
            final = answer or note
        else:
            status = "completed"
            final = answer

        return {
            "status": status,
            "final_answer": final,
            "steps": [f"  finalize: status={status}"],
        }

    def route_after_agent(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "tools"
        return "finalize"

    def route_after_reflect(state: AgentState) -> str:
        if (
            enforcer.calls >= enforcer.max_calls
            or enforcer.cost_usd >= enforcer.max_cost_usd
        ):
            return "finalize"
        return "agent"

    return {
        "agent": agent_node,
        "tools": tool_executor_node,
        "reflect": reflect_node,
        "finalize": finalize_node,
        "route_after_agent": route_after_agent,
        "route_after_reflect": route_after_reflect,
    }
