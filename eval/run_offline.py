"""Run the offline evaluation.

    # LangSmith experiment (needs LANGSMITH_API_KEY; sync the dataset first)
    uv run python -m eval.dataset.upload
    uv run python -m eval.run_offline --split smoke

    # Same evaluation without LangSmith; prints the report and saves JSON
    uv run python -m eval.run_offline --local --split smoke

Options:
    --split smoke|full     which cases (default: smoke)
    --cases G03,G08        only these case ids (handy when debugging one case)
    --model ID             agent model (default: the app's LLM_MODEL)
    --judge-model ID       judge model (default: eval.config.JUDGE_MODEL)
    --no-judges            trajectory checks only: free and fast
    --repetitions N        run each case N times (use 3 before trusting a comparison)

Each run starts from a freshly built database (eval-design §3.4), runs one case
at a time on its own copy of it, and prints the report from eval/report.py.
"""
from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import os
import sys
import time
from typing import Any

from eval import config  # noqa: F401  — must come before any app import

from app.agent.config import PROMPT_VERSION
from app.agent.models import resolve
from eval import report
from eval.dataset import load_cases
from eval.evaluators.judges import build_judges
from eval.evaluators.trajectory import TRAJECTORY_EVALUATORS
from eval.target import build_pristine_db, make_target


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--split", default="smoke", choices=["smoke", "full"])
    p.add_argument("--cases", default="", help="comma-separated case ids")
    p.add_argument("--model", default=None)
    p.add_argument("--judge-model", default=config.JUDGE_MODEL)
    p.add_argument("--no-judges", action="store_true")
    p.add_argument("--repetitions", type=int, default=1)
    p.add_argument("--local", action="store_true", help="run without LangSmith")
    return p.parse_args(argv)


def evaluators_for(args) -> list:
    judges = [] if args.no_judges else build_judges(args.judge_model)
    return [_skip_failed_runs(ev) for ev in (*TRAJECTORY_EVALUATORS, *judges)]


def _skip_failed_runs(evaluator):
    """Don't grade a run that produced no outputs (the agent errored): a score
    of 0 there would blame the agent for an outage."""
    async def guarded(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        if not outputs or "trajectory" not in outputs:
            return {"key": evaluator.__name__, "score": None,
                    "comment": "skipped: the agent run failed"}
        result = evaluator(inputs=inputs, outputs=outputs, reference_outputs=reference_outputs)
        return await result if inspect.isawaitable(result) else result

    guarded.__name__ = evaluator.__name__
    return guarded


# ---------------------------------------------------------------- local -----

#: Stop after this many cases in a row fail outright: by then it is a key,
#: credit or network problem, and every further case would fail the same way.
MAX_CONSECUTIVE_ERRORS = 3


async def _call(evaluator, inputs, outputs, reference) -> list[dict]:
    """Call one evaluator; flatten `{"results": [...]}` into a list.

    A failing evaluator (say, a judge call that times out) is recorded as an
    error for that key only. It must not cost the rest of the run.
    """
    name = getattr(evaluator, "__name__", "evaluator")
    try:
        result = evaluator(inputs=inputs, outputs=outputs, reference_outputs=reference)
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:
        return [{"key": name, "score": None, "comment": f"EVALUATOR ERROR: {_short(exc)}",
                 "error": True}]
    return result["results"] if "results" in result else [result]


def _short(exc: Exception) -> str:
    return f"{type(exc).__name__}: {str(exc)[:300]}"


async def run_local(cases: list[dict], args, path) -> list[dict]:
    """Run every case, saving the report after each one, so an interrupted or
    failed run keeps everything it finished."""
    target = make_target(args.model)
    evaluators = evaluators_for(args)
    rows: list[dict] = []
    consecutive_errors = 0

    for rep in range(args.repetitions):
        for case in cases:
            case_id = case["metadata"]["case_id"]
            label = case_id if args.repetitions == 1 else f"{case_id}.{rep + 1}"
            started = time.monotonic()
            row = await _run_case(target, evaluators, case, label)
            rows.append(row)
            save_local(rows, path)

            status = (f"ERROR  {row['error']}" if row.get("error") else
                      f"{len(row['outputs']['trajectory'])} tool calls  "
                      f"exit={row['outputs']['exit_reason']}")
            print(f"  {label}  {time.monotonic() - started:5.1f}s  {status}", flush=True)

            consecutive_errors = consecutive_errors + 1 if row.get("error") else 0
            if consecutive_errors >= MAX_CONSECUTIVE_ERRORS:
                print(f"\nStopping: {MAX_CONSECUTIVE_ERRORS} cases in a row failed "
                      "(check the API key, credit balance and network).", flush=True)
                return rows
    return rows


async def _run_case(target, evaluators, case: dict, label: str) -> dict:
    try:
        outputs = await target(case["inputs"])
    except Exception as exc:
        return {"case_id": label, "error": f"agent: {_short(exc)}", "scores": {}}

    # Evaluators are independent of each other, so grade concurrently.
    batches = await asyncio.gather(
        *(_call(ev, case["inputs"], outputs, case["outputs"]) for ev in evaluators))
    results = [r for batch in batches for r in batch]
    row = {"case_id": label, "answer": outputs["answer"], "outputs": outputs,
           "scores": {r["key"]: (r["score"], r.get("comment")) for r in results}}
    errors = [r["comment"] for r in results if r.get("error")]
    if errors:
        row["evaluator_errors"] = errors
    return row


def report_path(args):
    folder = config.CACHE_DIR / "reports"
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{time.strftime('%Y%m%d-%H%M%S')}-{args.split}.json"


def save_local(rows: list[dict], path) -> None:
    path.write_text(json.dumps(rows, indent=2, default=str), encoding="utf-8")


# ------------------------------------------------------------ LangSmith -----

async def run_langsmith(cases: list[dict], args, model_id: str) -> list[dict]:
    from langsmith import Client

    client = Client()
    wanted = {c["metadata"]["case_id"] for c in cases}
    # --cases picks by id across splits; otherwise take the whole split.
    splits = None if args.cases else [args.split]
    examples = [ex for ex in client.list_examples(dataset_name=config.DATASET_NAME, splits=splits)
                if (ex.metadata or {}).get("case_id") in wanted]
    if not examples:
        sys.exit(f"No examples found in LangSmith dataset '{config.DATASET_NAME}'. "
                 "Run: uv run python -m eval.dataset.upload")

    results = await client.aevaluate(
        make_target(args.model),
        data=examples,
        evaluators=evaluators_for(args),
        experiment_prefix=f"{model_id}-prompt-v{PROMPT_VERSION}",
        metadata={
            "agent_model": model_id,
            "prompt_version": PROMPT_VERSION,
            "judge_model": None if args.no_judges else args.judge_model,
            "rubric_version": config.RUBRIC_VERSION,
            "split": args.split,
        },
        max_concurrency=1,          # the app's DB is process-wide: one case at a time
        num_repetitions=args.repetitions,
    )

    rows = []
    async for row in results:
        case_id = (row["example"].metadata or {}).get("case_id", "?")
        if row["run"].error:
            rows.append({"case_id": case_id, "error": row["run"].error.strip().splitlines()[-1][:300],
                         "scores": {}})
            continue
        scores = {r.key: (r.score, r.comment) for r in row["evaluation_results"]["results"]}
        rows.append({"case_id": case_id, "answer": (row["run"].outputs or {}).get("answer"),
                     "scores": scores})
    print(f"\nLangSmith experiment: {results.experiment_name}")
    return rows


# ------------------------------------------------------------------ main ----

def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    model_id = resolve(args.model).id           # fails fast on an unusable model

    cases = load_cases(args.split)
    if args.cases:
        ids = {c.strip() for c in args.cases.split(",")}
        cases = [c for c in load_cases() if c["metadata"]["case_id"] in ids]
    if not cases:
        sys.exit("No cases selected.")

    if not args.local and not os.environ.get("LANGSMITH_API_KEY"):
        sys.exit("LANGSMITH_API_KEY is not set (add it to .env), or run with --local.")

    print("Building a fresh eval database …", flush=True)
    build_pristine_db()
    print(f"Running {len(cases)} case(s) on {model_id}"
          f"{'' if args.no_judges else f', judged by {args.judge_model}'} …", flush=True)

    if args.local:
        # --local means "no LangSmith": with LANGSMITH_TRACING=true in .env,
        # LangChain would otherwise still send every model and tool call to
        # the LANGSMITH_PROJECT tracing project.
        os.environ["LANGSMITH_TRACING"] = "false"
        path = report_path(args)
        rows = asyncio.run(run_local(cases, args, path))
    else:
        rows = asyncio.run(run_langsmith(cases, args, model_id))
        path = None

    print()
    print(report.render(rows))
    if path:
        print(f"\nFull outputs and judge reasoning: {path}")


if __name__ == "__main__":
    main()
