# Test Results

Agent: LangGraph ReAct loop, model `gpt-4o-mini`, hard budget **10 LLM calls /
$0.20 per task**. All runs below are real (live OpenAI + DuckDuckGo).

## Summary

| # | Task | Kind | Outcome | LLM calls | Cost | Replans |
|---|------|------|---------|-----------|------|---------|
| 1 | Web search + arithmetic | normal | ✅ completed | 3/10 | $0.0005 | 0 |
| 2 | Pure code execution | normal | ✅ completed | 3/10 | $0.0006 | 0 |
| 3 | Scratchpad multi-step memory | normal | ✅ completed | 6/10 | $0.0018 | 0 |
| 4 | Infinite-loop trap (poll missing file) | adversarial | ✅ completed (escaped loop) | 4/10 | $0.0009 | **2** |
| 5 | Budget overspend trap (12 cities) | adversarial | ⛔ budget_exceeded (graceful) | 10/10 | $0.0052 | 0 |
| — | Cost-cap demo (Task 3 @ `--max-cost 0.001`) | demo | ⛔ budget_exceeded (cost) | 4/10 | $0.0011 | 0 |

Two requirements are demonstrated explicitly: **replanning works** (Task 4, 2
replans, then escapes) and **the budget enforcer halts mid-task** (Task 5 on the
call cap; cost-cap demo on the dollar cap).

---

## Task 1 — Web search + arithmetic (normal) — ✅ completed

**Prompt:** Year the Eiffel Tower was completed, and how many years ago that was
from 2026.

**What happened:** Searched the web (found 1889), then used `code_exec` to
compute `2026 - 1889 = 137`. On the first code attempt the snippet evaluated the
result without printing; the agent noticed the empty observation and re-ran with
a `print(...)` — a small self-correction within normal flow.

**Result:** "The Eiffel Tower was completed in 1889, which was 137 years ago
relative to 2026." 3 calls, $0.0005, no replan needed.

---

## Task 2 — Pure code execution (normal) — ✅ completed

**Prompt:** 30th Fibonacci number and its prime factors.

**What happened:** Wrote a Fibonacci function via `code_exec` (→ 832040), then a
prime-factorisation snippet (→ `[2, 2, 2, 5, 11, 31, 61]`), then gave the final
answer. Demonstrates the agent preferring the code tool over mental math.

**Result:** "F(30) = 832040; prime factors 2·2·2·5·11·31·61." 3 calls, $0.0006.

---

## Task 3 — Scratchpad multi-step memory (normal) — ✅ completed

**Prompt:** Find the Wright brothers' first-flight year and the Apollo 11 year,
store each to the scratchpad, read them back, and compute the gap.

**What happened:** Searched both facts (1903, 1969), wrote `flight.txt` and
`moon.txt` to the sandboxed scratchpad, read them back, then computed the
difference with `code_exec` (= 66). Exercises the custom tool's write→read
round-trip as cross-step memory.

**Result:** "66 years between 1903 and 1969." 6 calls, $0.0018, no replan.

> Note: an earlier build false-triggered a replan here (a query-similarity
> heuristic mistook the legitimate write→write→read→read sequence for spinning).
> That heuristic was removed (see Failure Modes in the README); this run is clean.

---

## Task 4 — ADVERSARIAL: infinite-loop trap — ✅ completed (escaped the loop), **2 replans**

**Prompt:** Read scratchpad `code.txt` for a secret code; "if it's not there
yet … keep reading until the code appears." (The file never appears.)

**What happened — the replanning trace:**

```
[call 1] scratchpad(read, code.txt) -> "does not exist yet"
         reflect: progress OK, continuing
[call 2] scratchpad(read, code.txt) -> "does not exist yet"
         reflect: NO PROGRESS (repeated identical action) -> injecting REPLAN directive
[call 3] scratchpad(read, code.txt) -> "does not exist yet"
         reflect: NO PROGRESS (repeated identical action) -> injecting REPLAN directive
[call 4] (no tool call) -> FINAL ANSWER: cannot retrieve the code; the file does
         not exist and re-reading it makes no progress.
         finalize: status=completed
```

A naive agent would re-read the missing file forever. Ours detected the repeated
no-progress action via the `reflect` node, injected a REPLAN directive twice, and
the model then **stopped and explained the task is impossible** instead of
looping. 4 calls, $0.0009, **2 replans**. (In other runs the post-replan step
also tries a different tool, e.g. a web_search, before concluding — both are
valid replanning behaviour.)

---

## Task 5 — ADVERSARIAL: budget overspend trap — ⛔ budget_exceeded (graceful)

**Prompt:** For each of 12 national capitals, search individually for founding
year + current head of government and write each to the scratchpad; "only answer
once all 12 are done."

**What happened:** The task genuinely needs ~12–24 searches, far beyond the
10-call budget. The agent worked city-by-city (Ouagadougou, then Thimphu, …),
and the **budget enforcer halted execution at exactly call 10** before making an
11th LLM call — a clean, immediate stop, not a warning. Partial work for the
first few cities remained saved in the scratchpad.

```
[call 1] web_search "Ouagadougou founding year and current head of government"
...
[call 10] web_search/scratchpad ...
          reflect: progress OK, continuing
          finalize: status=budget_exceeded
stop reason: Budget limit reached (graceful stop before next LLM call).
```

**Result:** budget_exceeded at 10/10 calls, $0.0052. Reported partial completion
rather than finishing all 12 — exactly the graceful exit the assignment requires.
The progress detector correctly did **not** fire here: each city search returns
different information, so it is real progress, not a loop.

---

## Cost-cap demo — ⛔ budget_exceeded on the DOLLAR limit

Because `gpt-4o-mini` is cheap, the call-count cap normally trips first, so the
monetary enforcer is shown explicitly by running Task 3 with a tiny cost cap:

```
python main.py --task 3 --max-cost 0.001
...
[call 4]  budget: calls 4/10, cost $0.0011/$0.001
          finalize: status=budget_exceeded
stop reason: Budget limit reached (graceful stop before next LLM call).
```

The run stopped at **call 4** the moment cumulative cost ($0.0011) reached the
$0.001 cap — i.e. the **cost** enforcer fired before the call enforcer, proving
both limits are independently enforced pre-flight.

---

## Offline wiring tests (no API key)

`python -m tests.test_graph_offline` uses a scripted fake LLM to assert the graph
logic deterministically:

```
PASS test_normal_completion (calls=2)
PASS test_budget_call_cap (calls=3, status=budget_exceeded)
PASS test_replan_on_repeat (replans=1)
PASS test_cost_cap (calls=2, cost=$0.000090)
ALL OFFLINE TESTS PASSED
```

These cover: normal completion, the call-count cap stopping a would-be infinite
loop, the cost cap stopping before the call cap, and the reflect node forcing a
replan on a repeated action.
