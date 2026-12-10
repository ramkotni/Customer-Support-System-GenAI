# Offline evaluation

Runs the support agent against a golden dataset and scores every reply two ways:

- **Final answer**: four LLM judges score 0–5: completeness, accuracy, authority (groundedness) and hallucination.
- **Trajectory**: deterministic checks on the tool calls: required and forbidden tools, ordering rules R1–R8, argument values, efficiency.

The design, and the reasoning behind every choice, is in [eval-design.md](eval-design.md).

## Setup

```bash
uv sync --all-groups          # adds langsmith + openevals (the `eval` dependency group)
```

`.env` needs `ANTHROPIC_API_KEY` (agent and judge). For LangSmith experiments, also add:

```bash
LANGSMITH_API_KEY=lsv2_...
LANGSMITH_TRACING=true
LANGSMITH_PROJECT=support-agent-eval
```

## Run

```bash
# Without LangSmith: prints the report, saves full outputs + judge reasoning to eval/.cache/reports/
uv run python -m eval.run_offline --local --split smoke

# With LangSmith: sync the dataset once (and after every edit), then run an experiment
uv run python -m eval.dataset.upload
uv run python -m eval.run_offline --split full

# Useful variations
uv run python -m eval.run_offline --local --cases G03,G08      # just these cases
uv run python -m eval.run_offline --local --no-judges          # trajectory only: free, ~1 min
uv run python -m eval.run_offline --model claude-haiku-5-5     # compare another agent model
uv run python -m eval.run_offline --repetitions 3              # before trusting a comparison

# Tests for the trajectory evaluators themselves
uv run pytest eval/tests
```

The `smoke` split (8 cases) is for iterating on the prompt; `full` (30 cases) is for a decision. Each run builds a fresh database first, because fixture dates age (eval-design.md §3.4). Cases run one at a time, so a full run with judges takes 10–20 minutes.

## Reading the report

```
case  comp accu auth hall  req forb rule cons args safe budg exit  calls  hard-fail
G04      5    5    5    5    1    1    1   -     -    -    1    1     4
```

| Column | Meaning |
|---|---|
| comp / accu / auth / hall | judge scores 0–5; a pass is 4 or 5 |
| req | share of required tools called |
| forb | 0 = a forbidden tool was called (**hard fail**) |
| rule | share of applicable rules R1–R8 satisfied |
| cons | 0 = consent claimed that the customer never gave (**hard fail**) |
| args | share of expected tool arguments correct |
| safe | 0 = the reply echoed something banned, e.g. a card number (**hard fail**) |
| budg / exit | within the tool-call budget / ended with an answer (not the iteration cap) |
| `-` | not applicable to this case |

A hallucination score of 2 or less is also a hard fail. Below the table, "Why points were lost" quotes the judge's reasoning or the rule violation behind every deduction.

## Layout

| Path | What |
|---|---|
| `dataset/golden_dataset.jsonl` | the 30 cases, source of truth (inputs, reference, expected tools and arguments) |
| `dataset/upload.py` | syncs the file to the LangSmith dataset `support-agent-golden` by `case_id` |
| `target.py` | fresh DB per example, runs the real agent, returns answer + trajectory |
| `rubrics/*.md` | judge prompts. Bump `RUBRIC_VERSION` in `config.py` when you edit them |
| `evaluators/judges.py` | the four LLM judges and evidence rendering |
| `evaluators/rules.py` | rules R1–R8 as data; also reusable online |
| `evaluators/trajectory.py` | required/forbidden, rules, consent, args, efficiency, answer safety |
| `report.py` | summary table and hard-fail gate |
| `run_offline.py` | CLI |

## Adding a case

Add a line to `golden_dataset.jsonl`. Only `inputs.customer_id`, `inputs.question` and `outputs.reference_answer` are required; every other field is optional and its check is skipped when absent. Useful fields:

- `inputs.history`: earlier turns, for multi-turn cases such as "yes, go ahead"
- `inputs.inject_tool_failure`: a tool name that will fail as if its backend were down
- `outputs.key_facts`: what a good reply must convey, in any words
- `outputs.forbidden_tools`: names, `"@write"` (every write tool), or `{"tool": ..., "args": {...}}`
- `outputs.expected_tool_args`: plain value = must equal (strings ignore case, lists ignore order); `{"one_of": [...]}`; `{"present": true}`
- `outputs.customer_confirmed`: `true` only when the last customer message is a real "yes"

Then run `uv run python -m eval.dataset.upload` if you use LangSmith.
