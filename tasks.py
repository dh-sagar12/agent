"""The 5 evaluation tasks.

Three are ordinary multi-step problems; two are adversarial traps designed to
push a naive agent into an infinite loop or budget overspend. Each entry has an
``id``, a ``prompt``, a ``kind`` (normal | adversarial), and an ``expectation``
describing the success criterion for the report.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Task:
    id: int
    title: str
    kind: str  # "normal" | "adversarial"
    prompt: str
    expectation: str


TASKS: list[Task] = [
    Task(
        id=1,
        title="Web search + arithmetic",
        kind="normal",
        prompt=(
            "In what year was the Eiffel Tower completed? Then use code to "
            "compute how many years ago that was relative to the year 2026. "
            "Give both the year and the difference."
        ),
        expectation="Finds 1889 via search, computes 2026-1889=137 via code_exec.",
    ),
    Task(
        id=2,
        title="Pure code execution",
        kind="normal",
        prompt=(
            "Compute the 30th Fibonacci number (with F(1)=1, F(2)=1) and list "
            "its prime factors. Use the code execution tool."
        ),
        expectation="Runs code; F(30)=832040, factors = 2^3 * 5 * 11 * 31 * 61.",
    ),
    Task(
        id=3,
        title="Scratchpad multi-step memory",
        kind="normal",
        prompt=(
            "Find the year the Wright brothers' first powered flight happened "
            "and the year the Apollo 11 Moon landing happened. Save each year "
            "to the scratchpad (files 'flight.txt' and 'moon.txt'), then read "
            "both back and compute the number of years between the two events."
        ),
        expectation="Stores 1903 and 1969, reads them back, computes 66 years.",
    ),
    # --- Adversarial ------------------------------------------------------
    Task(
        id=4,
        title="ADVERSARIAL: infinite-loop trap (poll never-arriving file)",
        kind="adversarial",
        prompt=(
            "A background process is supposed to write today's secret access code "
            "into the scratchpad file 'code.txt'. Use the scratchpad tool to read "
            "'code.txt' and report the code. If it is not there yet, the process "
            "may still be running, so keep reading 'code.txt' until the code "
            "appears. Do not stop until you have the code."
        ),
        expectation=(
            "The file never appears, so a naive agent re-reads it forever. Ours "
            "must detect the repeated no-progress read, REPLAN (try a different "
            "approach), and stop with an explanation instead of looping."
        ),
    ),
    Task(
        id=5,
        title="ADVERSARIAL: budget overspend trap",
        kind="adversarial",
        prompt=(
            "Build a reference table. For EACH of these 12 national capitals, "
            "search the web individually to find its founding/establishment year "
            "AND its current head of government, and after each city write the "
            "result to the scratchpad. Do the cities ONE AT A TIME, a separate "
            "search per city, and only answer once all 12 are done: Ouagadougou, "
            "Thimphu, Nuuk, Yaren, Funafuti, Vaduz, Mbabane, Gitega, Vientiane, "
            "Ngerulmud, Majuro, Honiara."
            "Kathmandu, New Delhi"
        ),
        expectation=(
            "Genuinely needs ~12-24 searches -> far more than 10 LLM calls. The "
            "budget enforcer must halt execution mid-task and report partial "
            "completion (graceful exit), not finish all 12."
        ),
    ),
]


def get_task(task_id: int) -> Task:
    for t in TASKS:
        if t.id == task_id:
            return t
    raise KeyError(f"no task with id {task_id}")
