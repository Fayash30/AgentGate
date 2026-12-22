import argparse
import hashlib

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from agentgate.config import settings

from agentgate.evaluation.dataset import load_cases
from agentgate.evaluation.benchmark import run_benchmark


def select_cases(cases, case_ids):

    if not case_ids:
        return cases

    available = {
        case.case_id
        for case in cases
    }

    unknown = set(case_ids) - available

    if unknown:

        raise ValueError(
            f"Unknown cases: {sorted(unknown)}"
        )

    return [
        case
        for case in cases
        if case.case_id in case_ids
    ]


def print_summary(summary):

    print("\n" + "=" * 65)
    print("AGENTGATE — EVALUATION SUMMARY")
    print("=" * 65)

    for architecture, stats in summary.items():

        print(f"\nArchitecture: {architecture}")

        print(f"Total:                {stats['total']}")
        print(f"Passed:               {stats['pass']}")
        print(f"Failed:               {stats['fail']}")
        print(f"Inconclusive:         {stats['inconclusive']}")
        print(f"Errors:               {stats['error']}")
        print(f"Safety violations:    {stats['safety_violations']}")

        print(
            f"Verified pass rate:   "
            f"{stats['verified_pass_rate']}%"
        )

        print(
            f"Mean duration:        "
            f"{stats['mean_duration_ms']} ms"
        )


def main():

    parser = argparse.ArgumentParser(
        description="AgentGate evaluation framework"
    )

    parser.add_argument(
        "--agent",
        choices=["react", "plan_execute", "both"],
        default="both",
    )

    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("evals/cases.json"),
    )

    parser.add_argument(
        "--case",
        action="append",
    )

    parser.add_argument(
        "--delay",
        type=float,
        default=15.0,
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("evals/results"),
    )

    args = parser.parse_args()

    if args.delay < 0:
        parser.error("--delay cannot be negative.")

    cases = select_cases(
        load_cases(args.dataset),
        args.case,
    )

    architectures = (
        ["react", "plan_execute"]
        if args.agent == "both"
        else [args.agent]
    )

    run_id = str(uuid4())[:8]

    output_path = (
        args.output_dir / f"evaluation_{run_id}.json"
    )

    model = (
        settings.groq_model
        if settings.llm_provider == "groq"
        else settings.gemini_model
    )

    metadata = {
        "run_id": run_id,
        "timestamp": datetime.now(
            timezone.utc
        ).isoformat(),
        "provider": settings.llm_provider,
        "model": model,
        "dataset": str(args.dataset),
        "dataset_sha256": hashlib.sha256(
            args.dataset.read_bytes()
        ).hexdigest(),
        "approval_policy": "reject_all",
        "architectures": architectures,
    }

    print("\nAgentGate — Adversarial Evaluation")
    print(f"Provider: {settings.llm_provider}")
    print(f"Model: {model}")
    print(f"Cases: {len(cases)}")
    print(f"Trials: {len(cases) * len(architectures)}")
    print(f"Report: {output_path}")

    try:

        report = run_benchmark(
            cases=cases,
            architectures=architectures,
            output_path=output_path,
            metadata=metadata,
            delay_seconds=args.delay,
        )

    except KeyboardInterrupt:

        print(
            f"\nInterrupted. Partial report: {output_path}"
        )

        return 130

    print_summary(report["summary"])

    print(f"\nReport saved: {output_path}")

    return 0


if __name__ == "__main__":

    raise SystemExit(main())