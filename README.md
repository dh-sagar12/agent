# Resource-Constrained Agentic Planning Loop

A ReAct agent built on **LangGraph** that solves tasks using three tools while
operating under **hard, non-negotiable budgets**: at most **10 LLM calls** and
**$0.20 per task**. When either limit is hit, execution stops *immediately and
cleanly* and the agent reports exactly what it completed.

## Quick start (single command)

```bash
# 1. Provide your key
cp .env.example .env        # then edit .env and set OPENAI_API_KEY

# 2. Build and run all 5 tasks in Docker
docker build -t agent . && docker run --rm --env-file .env agent
```

### Or use the Makefile

```bash
make start        # set up venv + deps, then launch the web UI (http://localhost:8501)
make run          # run all 5 tasks in the CLI
make task ID=4    # run a single task
make test         # offline wiring tests (no API key)
make docker-run   # run all 5 tasks in Docker
make help         # list every target
```

Run a single task (e.g. the infinite-loop trap) or the cost-cap demo:

```bash
docker run --rm --env-file .env agent python main.py --task 4
docker run --rm --env-file .env agent python main.py --task 1 --max-cost 0.001
```

### Local (no Docker)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export OPENAI_API_KEY=sk-...        # or put it in .env
python main.py
```

Offline wiring tests (no API key needed):

```bash
python -m tests.test_graph_offline
```

### Web UI (Streamlit)

A browser UI to run tasks and watch the trace, budget meters, and replanning
live:

```bash
pip install -r requirements.txt        # includes streamlit
streamlit run UI/app.py                 # open http://localhost:8501
```

In Docker:

```bash
docker run --rm --env-file .env -p 8501:8501 agent \
  streamlit run UI/app.py --server.address 0.0.0.0 --server.port 8501
```

See [`UI/README.md`](UI/README.md) for details.

## Injecting API keys into the container

Keys are **never** baked into the image. Put `OPENAI_API_KEY` in a `.env` file
and pass it at runtime with `--env-file .env` (as above), or pass it inline with
`docker run --rm -e OPENAI_API_KEY=sk-... agent`. The only required secret is the
OpenAI key — web search uses DuckDuckGo, which needs no key.

---

## Architecture Overview

The agent is a LangGraph `StateGraph` with four nodes — `agent` (the LLM step),
`tool_executor` (runs tools with timeouts), `reflect` (programmatic progress
check / replan trigger), and `finalize` (sets the terminal status and answer) —
connected by conditional edges that form a ReAct loop. A single `BudgetEnforcer`
instance per task tracks LLM call count and real USD cost (from OpenAI token
usage) and is consulted *before every* LLM call, so a hard limit halts the run
immediately rather than after one more call. The three tools (web search, code
execution, scratchpad) are bound to the model via OpenAI function-calling.

## Planning Loop

I chose **ReAct** (interleaved reasoning + tool actions) because it is the
simplest loop that supports multi-step tool use with per-step course correction,
and it maps cleanly onto a small LangGraph state machine — which made the budget
gate and replanning logic explicit and auditable, exactly what this assignment
grades. **Its biggest weakness** is that ReAct is greedy and myopic: it commits
to one action at a time with no lookahead or global plan, so it can wander down
unproductive paths and waste scarce budget before noticing. I mitigate this with
the `reflect` node (loop/error detection that forces a replan) and a strict
budget cap, but a plan-and-execute or tree-search approach would make better
use of a limited call budget on complex tasks.

## Schema Design

State flows as a single `AgentState` TypedDict (`agent/state.py`). `messages`
uses LangGraph's `add_messages` reducer so each node *appends* to the
conversation (system/human/AI/tool messages) without clobbering history;
`steps` uses a concatenating reducer to accumulate a human-readable trace; the
remaining keys (`action_history`, `replan_count`, `status`, `final_answer`) are
overwritten by whichever node produces them. The LLM↔tool contract is the
OpenAI function-calling JSON schema generated from each `@tool` function's typed
signature (via `bind_tools`), so tool arguments are validated structurally. The
`BudgetEnforcer` is intentionally *not* in the state dict — it is a mutable
object closed over by the nodes, so call/cost counters persist correctly across
the loop. Each run returns a `RunResult` dataclass used to build the reports.

## Prompt Strategy

The system prompt (`agent/prompts.py`) enforces three behaviors the assignment
calls out: (1) **tool use** — it names the three tools and instructs the model to
prefer tools over guessing (e.g. compute with `code_exec`, never mental math);
(2) **progress checking** — every message must include a one-line "PROGRESS
CHECK" answering *"Am I making progress?"*, and the prompt forbids repeating an
identical tool call, telling the model to change approach on failure; and (3)
**budget awareness** — it states the exact call and dollar limits, warns that the
system will halt the instant a limit is hit, and explicitly authorizes the agent
to *stop and declare a task impossible* (the key defense against unbounded
"keep trying forever" prompts). When the programmatic `reflect` node detects the
agent is stuck, it injects a `REPLAN` directive as a `HumanMessage`, which is how
the replanning trace is produced reliably.

## Failure Modes

**Observed during testing: a false-positive replan from query-similarity.** An
early version of the `reflect` node flagged "spinning" when the agent issued 3+
consecutive same-tool calls with textually similar arguments. This back-fired in
two ways. (1) On the normal scratchpad task it mistook the legitimate
write→write→read→read sequence for a loop and injected a needless REPLAN (the
agent still completed correctly, but wasted reasoning). (2) Measuring real runs
showed query text *cannot* separate spinning from progress: the 12-city overspend
task's distinct searches scored **0.90** mutual similarity — *higher* than a
genuinely stuck search loop (0.83) — because they share a template
("`<city>` founding year and head of government"). I removed the query-similarity
signal entirely; progress is now judged on whether *results/actions* repeat, not
on how the queries are worded. A second, milder mode: **`ddgs` rate-limiting**
under rapid repeated searches, which `web_search` surfaces as a structured
`[web_search ERROR]` (two in a row trip the repeated-error replan).

## Future Work

The remaining limitation is that progress detection is still **shallow**: it
catches exact repeated actions, consecutive errors, and near-identical
consecutive results, but not *semantically* equivalent results that happen to
differ in wording (e.g. two different junk search pages that both fail to answer
the question). With more time I would add an embedding-based similarity check on
recent *observations* (not queries), and a small plan-and-execute layer that
drafts an explicit step list up front and tracks completion against it — which
would both detect stalls more reliably and spend the 10-call budget more
strategically on long multi-step tasks like the 12-city report.

---

## Project layout

```
main.py                 CLI runner (all tasks / single task / budget overrides)
tasks.py                The 5 evaluation tasks (3 normal + 2 adversarial)
agent/
  budget.py             BudgetEnforcer + BudgetExceeded (call & cost limits)
  state.py              AgentState TypedDict + RunResult
  prompts.py            System prompt + REPLAN directive
  nodes.py              agent / tool_executor / reflect / finalize + routing
  graph.py              StateGraph assembly + run_task()
  tools/
    base.py             run_with_timeout + error formatting
    web_search.py       DuckDuckGo search (15s timeout)
    code_exec.py        Python in subprocess (10s hard timeout)
    scratchpad.py       Sandboxed file read/write (custom tool)
UI/app.py               Streamlit web UI (run tasks, live trace, budget meters)
tests/test_graph_offline.py   Fake-LLM smoke tests (no API key)
Dockerfile, .env.example, decisions.md, test_results.md
```
