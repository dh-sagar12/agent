# Engineering Decisions

Trade-offs made during development, in the required format.

- **I considered** LangChain's `AgentExecutor` (or the prebuilt `create_react_agent`)
  **but chose** a hand-wired LangGraph `StateGraph` with explicit `agent`, `tool_executor`,
  `reflect`, and `finalize` nodes **because** the hard budget is the central requirement,
  and `AgentExecutor` hides the loop body so I cannot guarantee a budget check runs *before
  every* LLM call. Owning the graph lets the `reflect → agent` conditional edge act as a
  pre-flight gate and lets the `agent` node raise on over-budget, giving a provably clean,
  immediate stop instead of "warn and continue".

- **I considered** spending a separate LLM call on reflection ("Am I making progress?")
  **but chose** a programmatic `reflect` node (repeated-action and repeated-error detection)
  plus a per-message progress check baked into the system prompt **because** with only 10
  calls in the budget, burning calls on meta-reasoning is wasteful, and a deterministic
  loop-detector both saves budget and gives a *reproducible* replanning trace (it fires on
  exactly the conditions that trap naive agents).

- **I considered** executing model-written code in-process with `exec()` **but chose**
  running it in a `subprocess` with `subprocess.run(timeout=...)` **because** `exec()` has no
  reliable, cross-platform wall-clock kill and a crash or hang would take down the whole
  agent; a subprocess gives an OS-level hard timeout, output capture, and crash isolation.

- **I considered** a paid search API (Tavily/SerpAPI) **but chose** DuckDuckGo via `ddgs`
  **because** it needs no API key, which keeps the project runnable with a single command
  and only one secret (the OpenAI key) — important for reproducibility and grading.

- **I considered** enforcing the budget only after each call (post-hoc) **but chose** a
  pre-flight `enforcer.check()` that raises `BudgetExceeded` *before* the call, combined with
  a routing gate **because** the assignment requires stopping the instant a limit is hit;
  checking afterward would allow one extra over-budget call to execute first.
