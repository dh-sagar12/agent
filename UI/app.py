"""Streamlit UI for the resource-constrained agentic planning loop.

Run from the project root:

    streamlit run UI/app.py

It surfaces the whole app in one place: pick a built-in task (or write your own),
set the hard budget, run the LangGraph agent, and watch the ReAct trace, budget
meters, and replanning events live.
"""

from __future__ import annotations

import os
import sys

import streamlit as st
from dotenv import load_dotenv

# Make the project root importable when launched as `streamlit run UI/app.py`.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from agent.graph import run_task  # noqa: E402
from agent.prompts import system_prompt  # noqa: E402
from agent.tools import TOOLS  # noqa: E402
from tasks import TASKS  # noqa: E402

load_dotenv(os.path.join(ROOT, ".env"))

st.set_page_config(
    page_title="Resource-Constrained Agent", page_icon="🧭", layout="wide"
)

STATUS_BADGE = {
    "completed": ("✅", "green"),
    "budget_exceeded": ("⛔", "orange"),
    "gave_up": ("🛑", "red"),
    "error": ("💥", "red"),
    "running": ("⏳", "gray"),
}


def line_icon(line: str) -> str:
    """Pick an emoji for a trace line based on its prefix."""
    s = line.strip()
    if s.startswith("[LLM call"):
        return "🧠"
    if s.startswith("-> action"):
        return "🔧"
    if s.startswith("<- observation"):
        return "👀"
    if s.startswith("thought"):
        return "💭"
    if "NO PROGRESS" in s:
        return "🔁"
    if s.startswith("reflect"):
        return "🔎"
    if s.startswith("finalize"):
        return "🏁"
    return "•"


# --------------------------------------------------------------------------- #
# Sidebar: configuration
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("⚙️ Configuration")

    env_key = os.environ.get("OPENAI_API_KEY", "")
    if env_key:
        st.success("OPENAI_API_KEY loaded from environment / .env")
    else:
        st.warning("No OPENAI_API_KEY found.")
    key_input = st.text_input(
        "OpenAI API key (optional override)",
        value="",
        type="password",
        help="Stored only in this session; overrides the env value for this run.",
    )
    if key_input:
        os.environ["OPENAI_API_KEY"] = key_input

    model = st.selectbox(
        "Model",
        ["gpt-4o-mini", "gpt-4o", "gpt-4.1-mini"],
        index=0,
    )

    st.subheader("Hard budget")
    max_calls = st.slider("Max LLM calls", 1, 20, 10)
    max_cost = st.select_slider(
        "Max cost (USD)",
        options=[0.001, 0.005, 0.01, 0.05, 0.10, 0.20, 0.50],
        value=0.20,
    )
    st.caption(
        "Defaults match the assignment (10 calls / $0.20). Lower the cost to "
        "$0.001 to watch the dollar enforcer fire first."
    )


# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #
st.title("🧭 Resource-Constrained Agentic Planning Loop")
st.caption(
    "LangGraph ReAct agent · 3 tools (web search · code exec · scratchpad) · "
    "hard budget enforced before every LLM call · reflect & replan."
)

tab_run, tab_tasks, tab_tools, tab_arch = st.tabs(
    ["▶️ Run", "📋 Tasks", "🛠️ Tools", "🏗️ Architecture"]
)


# --------------------------------------------------------------------------- #
# Run tab
# --------------------------------------------------------------------------- #
with tab_run:
    options = {f"Task {t.id} [{t.kind}] — {t.title}": t for t in TASKS}
    options_list = ["✍️ Custom task…"] + list(options.keys())
    choice = st.selectbox("Choose a task", options_list)

    if choice == "✍️ Custom task…":
        prompt = st.text_area(
            "Enter your task", height=120, placeholder="e.g. What is 17 * 23?"
        )
        expectation = ""
        kind = "custom"
    else:
        task = options[choice]
        prompt = st.text_area("Task prompt", value=task.prompt, height=120)
        expectation = task.expectation
        kind = task.kind

    if kind == "adversarial":
        st.info(f"🎯 Adversarial task — expected: {expectation}")
    elif expectation:
        st.caption(f"Expected: {expectation}")

    run_clicked = st.button("🚀 Run agent", type="primary", use_container_width=True)

    if run_clicked:
        if not os.environ.get("OPENAI_API_KEY"):
            st.error("Set an OPENAI_API_KEY in the sidebar or your .env to run.")
        elif not prompt.strip():
            st.error("Please enter a task prompt.")
        else:
            # Live budget meters.
            m1, m2, m3 = st.columns(3)
            calls_box = m1.empty()
            cost_box = m2.empty()
            replan_box = m3.empty()
            calls_box.metric("LLM calls", f"0 / {max_calls}")
            cost_box.metric("Cost (USD)", f"$0.0000 / ${max_cost:g}")
            replan_box.metric("Replans", "0")

            st.markdown("#### 🧵 Live trace")
            trace_ph = st.empty()  # replaced (not appended) on every step
            trace_lines: list[str] = []

            def on_step(line: str, snap: dict) -> None:
                trace_lines.append(f"{line_icon(line)} {line.strip()}")
                trace_ph.code("\n".join(trace_lines), language="text")
                calls_box.metric(
                    "LLM calls", f"{snap['calls']} / {snap['max_calls']}"
                )
                cost_box.metric(
                    "Cost (USD)",
                    f"${snap['cost']:.4f} / ${snap['max_cost']:g}",
                )
                replan_box.metric("Replans", str(snap["replans"]))

            with st.spinner("Agent is thinking…"):
                result = run_task(
                    prompt,
                    max_calls=max_calls,
                    max_cost_usd=float(max_cost),
                    model=model,
                    verbose=False,
                    on_step=on_step,
                )

            # Final budget snapshot.
            calls_box.metric("LLM calls", f"{result.calls_used} / {max_calls}")
            cost_box.metric(
                "Cost (USD)", f"${result.cost_usd:.4f} / ${max_cost:g}"
            )
            replan_box.metric("Replans", str(result.replan_count))

            icon, color = STATUS_BADGE.get(result.status, ("•", "gray"))
            st.markdown(f"### {icon} Status: :{color}[{result.status}]")
            if result.stop_reason:
                st.warning(f"Stop reason: {result.stop_reason}")

            st.markdown("#### 📨 Final answer")
            st.success(result.final_answer or "(no final answer)")

            with st.expander("Full raw trace"):
                st.code("\n".join(result.steps), language="text")


# --------------------------------------------------------------------------- #
# Tasks tab
# --------------------------------------------------------------------------- #
with tab_tasks:
    st.subheader("The 5 evaluation tasks")
    for t in TASKS:
        badge = "🎯 adversarial" if t.kind == "adversarial" else "🟢 normal"
        with st.expander(f"Task {t.id} — {t.title}  ·  {badge}"):
            st.markdown("**Prompt**")
            st.write(t.prompt)
            st.markdown("**Expected behaviour**")
            st.caption(t.expectation)


# --------------------------------------------------------------------------- #
# Tools tab
# --------------------------------------------------------------------------- #
with tab_tools:
    st.subheader("Tools available to the agent")
    st.caption("Exactly three, each timeout-guarded with no bare `except: pass`.")
    for tool in TOOLS:
        with st.expander(f"🛠️ {tool.name}"):
            st.write(tool.description)
    st.markdown("---")
    st.markdown("**System prompt** (enforces tool use, progress check, budget):")
    st.code(system_prompt(max_calls, float(max_cost)), language="text")


# --------------------------------------------------------------------------- #
# Architecture tab
# --------------------------------------------------------------------------- #
with tab_arch:
    st.subheader("How it works")
    st.markdown(
        """
**LangGraph `StateGraph`** wiring the ReAct loop:

```
START → agent ──(tool calls)──▶ tool_executor → reflect ──(budget ok)──▶ agent
          │                                          │
          └──(final answer)──▶ finalize ◀──(budget hit)──┘  → END
```

- **agent** — checks the budget *before* every LLM call (raises on over-budget),
  calls the model, records real token cost.
- **tool_executor** — runs the chosen tool with a hard timeout; errors become
  structured strings the agent can read.
- **reflect** — programmatic "Am I making progress?" check; on a repeated
  action / repeated error / near-identical result it injects a REPLAN directive.
- **finalize** — sets the terminal status (`completed` / `budget_exceeded`) and
  extracts the final answer.

The **budget is the real enforcer**: the `reflect → agent` edge is a pre-flight
gate, so no over-budget LLM call is ever made — execution stops cleanly and
reports exactly what completed.
        """
    )
