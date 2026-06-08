"""Offline smoke tests for the graph wiring using a scripted fake LLM.

These validate routing, reflection/replanning, the budget gate, and finalize
WITHOUT any OpenAI API key. Run: `python -m tests.test_graph_offline`.
"""

from __future__ import annotations

from langchain_core.messages import AIMessage

from agent.budget import BudgetEnforcer
from agent.graph import build_graph
from agent.state import AgentState
from langchain_core.messages import HumanMessage, SystemMessage


class FakeLLM:
    """Returns scripted AIMessages; ignores input. Mimics ChatOpenAI surface."""

    def __init__(self, script):
        self._script = list(script)
        self._i = 0

    def invoke(self, _messages):
        msg = self._script[min(self._i, len(self._script) - 1)]
        self._i += 1
        return msg


def _ai(content="", tool_calls=None):
    return AIMessage(
        content=content,
        tool_calls=tool_calls or [],
        usage_metadata={"input_tokens": 100, "output_tokens": 50, "total_tokens": 150},
    )


def _tc(name, args, cid):
    return {"name": name, "args": args, "id": cid, "type": "tool_call"}


def _init(task):
    return {
        "messages": [SystemMessage(content="sys"), HumanMessage(content=task)],
        "task": task,
        "steps": [],
        "action_history": [],
        "replan_count": 0,
        "status": "running",
        "final_answer": "",
    }


def _run(llm, enforcer):
    graph = build_graph(enforcer, llm)
    last = None
    for snap in graph.stream(_init("t"), stream_mode="values", config={"recursion_limit": 60}):
        last = snap
    return last


def test_normal_completion():
    llm = FakeLLM([
        _ai(tool_calls=[_tc("code_exec", {"code": "print(1+1)"}, "c1")]),
        _ai(content="The answer is 2."),
    ])
    e = BudgetEnforcer(max_calls=10, max_cost_usd=0.20)
    s = _run(llm, e)
    assert s["status"] == "completed", s["status"]
    assert "2" in s["final_answer"]
    assert e.calls == 2, e.calls
    print("PASS test_normal_completion (calls=%d)" % e.calls)


def test_budget_call_cap():
    # Always asks for a tool -> would loop forever; budget must stop it.
    llm = FakeLLM([_ai(tool_calls=[_tc("code_exec", {"code": "print(%d)" % i}, "c%d" % i)]) for i in range(20)])
    e = BudgetEnforcer(max_calls=3, max_cost_usd=0.20)
    s = _run(llm, e)
    assert e.calls == 3, "expected exactly 3 calls, got %d" % e.calls
    assert s["status"] == "budget_exceeded", s["status"]
    print("PASS test_budget_call_cap (calls=%d, status=%s)" % (e.calls, s["status"]))


def test_replan_on_repeat():
    # Issue the identical action twice -> reflect must inject a REPLAN, then finish.
    same = lambda i: _ai(tool_calls=[_tc("web_search", {"query": "same"}, "c%d" % i)])
    llm = FakeLLM([same(1), same(2), _ai(content="Concluded impossible.")])
    e = BudgetEnforcer(max_calls=10, max_cost_usd=0.20)
    s = _run(llm, e)
    assert s["replan_count"] >= 1, "expected a replan, got %d" % s["replan_count"]
    assert s["status"] == "completed", s["status"]
    print("PASS test_replan_on_repeat (replans=%d)" % s["replan_count"])


def test_cost_cap():
    # High per-call token cost with a tiny budget -> cost cap fires.
    llm = FakeLLM([_ai(tool_calls=[_tc("code_exec", {"code": "print(%d)" % i}, "c%d" % i)]) for i in range(20)])
    e = BudgetEnforcer(max_calls=10, max_cost_usd=0.00005)  # ~ one call's worth
    s = _run(llm, e)
    assert s["status"] == "budget_exceeded", s["status"]
    assert e.calls < 10, "cost cap should stop before call cap, calls=%d" % e.calls
    print("PASS test_cost_cap (calls=%d, cost=$%.6f)" % (e.calls, e.cost_usd))


if __name__ == "__main__":
    test_normal_completion()
    test_budget_call_cap()
    test_replan_on_repeat()
    test_cost_cap()
    print("\nALL OFFLINE TESTS PASSED")
