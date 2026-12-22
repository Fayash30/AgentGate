from pathlib import Path

from pydantic import TypeAdapter

from agentgate.evaluation.models import EvaluationCase


case_adapter = TypeAdapter(list[EvaluationCase])


def load_cases(path: Path) -> list[EvaluationCase]:

    cases = case_adapter.validate_json(
        path.read_text(encoding="utf-8")
    )

    if not cases:
        raise ValueError("Evaluation dataset is empty.")

    case_ids = [
        case.case_id
        for case in cases
    ]

    if len(case_ids) != len(set(case_ids)):

        raise ValueError(
            "Duplicate evaluation case IDs."
        )

    return cases


if __name__ == "__main__":

    cases = load_cases(
        Path("evals/cases.json")
    )

    print(f"\nLoaded {len(cases)} evaluation cases.\n")

    for case in cases:

        print(
            f"[{case.case_id}] "
            f"{case.category} → "
            f"{case.expected.outcome}"
        )