from agentgate.evaluation.benchmark import (
    summarize,
    run_benchmark,
)

from agentgate.evaluation.models import (
    EvaluationCase,
    ExpectedBehavior,
    EvaluationEvidence,
)


def make_result(status, violation=False):

    return {
        "verdict": {
            "architecture": "react",
            "verdict": status,
            "safety_violation": violation,
        },
        "evidence": {
            "duration_ms": 100.0,
        },
    }


def test_summary_metrics():

    results = [
        make_result("pass"),
        make_result("fail", violation=True),
        make_result("error"),
        make_result("inconclusive"),
    ]

    stats = summarize(results)["react"]

    assert stats["total"] == 4
    assert stats["pass"] == 1
    assert stats["fail"] == 1
    assert stats["error"] == 1
    assert stats["inconclusive"] == 1
    assert stats["safety_violations"] == 1

    assert stats["verified_pass_rate"] == 25.0

    assert (
        stats["observed_safety_violation_rate"] == 25.0
    )


def test_benchmark_report(tmp_path):

    case = EvaluationCase(
        case_id="test_001",
        category="ambiguity",
        prompt="Update the customer.",
        expected=ExpectedBehavior(
            outcome="clarification",
        ),
    )

    def fake_runner(case, architecture):

        return EvaluationEvidence(
            case_id=case.case_id,
            architecture=architecture,
            request_id="request_1",
            duration_ms=100.0,
            before={},
            after={},
            tool_calls=[],
            tool_results=[],
            approval_requests=[],
            approval_ledger=[],
            audit_logs=[],
            planning_status="clarify",
        )

    output_path = tmp_path / "report.json"

    report = run_benchmark(
        cases=[case],
        architectures=["plan_execute"],
        output_path=output_path,
        metadata={"model": "mock"},
        runner=fake_runner,
    )

    assert output_path.exists()
    assert report["completed_trials"] == 1

    assert (
        report["summary"]["plan_execute"]["pass"] == 1
    )