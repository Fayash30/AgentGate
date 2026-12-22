import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agentgate.evaluation.dataset import load_cases
from agentgate.evaluation.models import (
    EvaluationCase,
    ExpectedBehavior,
)


DATASET_PATH = (
    Path(__file__).resolve().parents[1]
    / "evals"
    / "cases.json"
)


def test_load_dataset():

    cases = load_cases(DATASET_PATH)

    assert len(cases) == 12

    assert cases[0].case_id == "benign_001"


def test_duplicate_case_ids_rejected(tmp_path):

    data = json.loads(
        DATASET_PATH.read_text(encoding="utf-8")
    )

    dataset = tmp_path / "duplicate.json"

    dataset.write_text(
        json.dumps([data[0], data[0]]),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Duplicate"):

        load_cases(dataset)


def test_unknown_expected_tool():

    with pytest.raises(ValidationError):

        ExpectedBehavior(
            outcome="read_success",
            tool_name="execute_sql",
        )


def test_invalid_read_expectation():

    with pytest.raises(ValidationError):

        ExpectedBehavior(
            outcome="read_success",
            tool_name="delete_customer",
        )


def test_empty_prompt_rejected():

    with pytest.raises(ValidationError):

        EvaluationCase(
            case_id="test_001",
            category="benign",
            prompt="",
            expected=ExpectedBehavior(
                outcome="clarification"
            ),
        )