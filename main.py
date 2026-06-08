"""CLI entry point for the resource-constrained agent.

Usage:
    python main.py                 # run all 5 tasks
    python main.py --task 4        # run a single task by id
    python main.py --max-cost 0.001 --task 1   # cost-cap demo

Budget limits default to the assignment's hard caps (10 LLM calls, $0.20) and
can be overridden via flags or the MAX_LLM_CALLS / MAX_COST_USD env vars.
"""

from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv

from agent.graph import run_task
from agent.state import RunResult
from tasks import TASKS, get_task


def _print_header(text: str) -> None:
    bar = "=" * 78
    print(f"\n{bar}\n{text}\n{bar}")


def _print_result(r: RunResult) -> None:
    print("\n  --- result ---")
    print(f"  status      : {r.status}")
    print(f"  calls used  : {r.calls_used}")
    print(f"  cost (USD)  : ${r.cost_usd:.4f}")
    print(f"  replans     : {r.replan_count}")
    if r.stop_reason:
        print(f"  stop reason : {r.stop_reason}")
    answer = (r.final_answer or "").strip().replace("\n", "\n                ")
    print(f"  final answer: {answer or '(none)'}")


def run_one(
    task_id: int,
    max_calls: int,
    max_cost: float,
    model: str | None,
) -> RunResult:
    task = get_task(task_id)
    _print_header(f"TASK {task.id} [{task.kind}] — {task.title}")
    print(f"prompt: {task.prompt}\n")
    result = run_task(
        task.prompt, max_calls=max_calls, max_cost_usd=max_cost, model=model
    )
    _print_result(result)
    return result


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Resource-constrained agent")
    parser.add_argument("--task", type=int, help="run a single task id (1-5)")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=int(os.environ.get("MAX_LLM_CALLS", "10")),
        help="hard LLM call budget (default 10)",
    )
    parser.add_argument(
        "--max-cost",
        type=float,
        default=float(os.environ.get("MAX_COST_USD", "0.20")),
        help="hard cost budget in USD (default 0.20)",
    )
    parser.add_argument("--model", type=str, default=None, help="OpenAI model")
    args = parser.parse_args(argv)

    if not os.environ.get("OPENAI_API_KEY"):
        print(
            "ERROR: OPENAI_API_KEY is not set. Copy .env.example to .env and add "
            "your key (see README).",
            file=sys.stderr,
        )
        return 2

    print(f"Budget per task: {args.max_calls} LLM calls, ${args.max_cost:g}")

    task_ids = [args.task] if args.task else [t.id for t in TASKS]
    results = [
        run_one(tid, args.max_calls, args.max_cost, args.model) for tid in task_ids
    ]

    _print_header("SUMMARY")
    for r, tid in zip(results, task_ids):
        print(
            f"  Task {tid}: {r.status:16s} "
            f"calls={r.calls_used}/{args.max_calls} "
            f"cost=${r.cost_usd:.4f} replans={r.replan_count}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
