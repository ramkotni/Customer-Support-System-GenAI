"""Sync `golden_dataset.jsonl` to the LangSmith dataset.

    uv run python -m eval.dataset.upload

Examples are matched on `metadata.case_id`: changed cases are updated in place,
new ones created, and cases removed from the file are deleted. Updating in place
(rather than delete-and-recreate) keeps each example's history across
experiments, so you can still compare how G08 scored last week and today.
"""
from __future__ import annotations

from langsmith import Client

from eval.config import DATASET_NAME
from eval.dataset import load_cases


def sync() -> None:
    client = Client()
    if client.has_dataset(dataset_name=DATASET_NAME):
        dataset = client.read_dataset(dataset_name=DATASET_NAME)
    else:
        dataset = client.create_dataset(
            DATASET_NAME,
            description="Golden dataset for the customer-support agent "
                        "(source: eval/dataset/golden_dataset.jsonl).",
        )

    existing = {
        (ex.metadata or {}).get("case_id"): ex
        for ex in client.list_examples(dataset_id=dataset.id)
    }
    cases = load_cases()
    created = updated = 0

    for case in cases:
        case_id = case["metadata"]["case_id"]
        fields = dict(
            inputs=case["inputs"],
            outputs=case["outputs"],
            metadata=case["metadata"],
            split=case["metadata"]["split"],
        )
        if case_id in existing:
            client.update_example(existing.pop(case_id).id, **fields)
            updated += 1
        else:
            client.create_example(dataset_id=dataset.id, **fields)
            created += 1

    for stale in existing.values():          # in LangSmith but no longer in the file
        client.delete_example(stale.id)

    print(f"{DATASET_NAME}: {created} created, {updated} updated, "
          f"{len(existing)} deleted ({len(cases)} cases).")


if __name__ == "__main__":
    sync()
