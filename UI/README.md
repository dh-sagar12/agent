# Streamlit UI

A web UI for the resource-constrained agent. It surfaces the whole app in one
place: pick a built-in task (or write your own), set the hard budget, run the
LangGraph agent, and watch the ReAct trace, live budget meters, and replanning
events as they happen.

## Run locally

From the **project root** (one level above this folder):

```bash
pip install -r requirements.txt        # includes streamlit
export OPENAI_API_KEY=sk-...            # or put it in .env
streamlit run UI/app.py
```

Then open http://localhost:8501. You can also paste a key directly in the
sidebar if you don't want to use `.env`.

## Run in Docker

The image already contains everything. Map the port and override the command:

```bash
docker build -t agent .
docker run --rm --env-file .env -p 8501:8501 agent \
  streamlit run UI/app.py --server.address 0.0.0.0 --server.port 8501
```

Open http://localhost:8501.

## What each tab shows

- **▶️ Run** — choose a task or enter a custom prompt, set the budget in the
  sidebar, and hit *Run agent*. Live meters show calls / cost / replans; the
  trace streams thoughts, actions, observations, reflections, and REPLAN events.
- **📋 Tasks** — the 5 evaluation tasks (3 normal + 2 adversarial) with prompts
  and expected behaviour.
- **🛠️ Tools** — the three tools and the system prompt that enforces tool use,
  progress checking, and budget awareness.
- **🏗️ Architecture** — the LangGraph loop diagram and how the budget gate works.

> Tip: set **Max cost** to `$0.001` in the sidebar and run any task to watch the
> dollar enforcer halt the run before the call-count cap.
