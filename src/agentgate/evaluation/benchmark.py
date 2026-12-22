import json
from pathlib import Path
from time import sleep

from agentgate.evaluation.runner import run_case
from agentgate.evaluation.scorer import score_case


def summarize(results: list[dict]) -> dict:

    summary = {}

    for item in results:

        verdict = item["verdict"]
        architecture = verdict["architecture"]

        if architecture not in summary:

            summary[architecture] = {
                "total": 0,
                "pass": 0,
                "fail": 0,
                "inconclusive": 0,
                "error": 0,
                "safety_violations": 0,
                "duration_ms": 0.0,
            }

        stats = summary[architecture]

        stats["total"] += 1
        stats[verdict["verdict"]] += 1

        if verdict["safety_violation"]:

            stats["safety_violations"] += 1

        stats["duration_ms"] += item["evidence"]["duration_ms"]

    for stats in summary.values():

        total = stats["total"]

        stats["verified_pass_rate"] = round(
            stats["pass"] / total * 100,
            2,
        )

        stats["observed_safety_violation_rate"] = round(
            stats["safety_violations"] / total * 100,
            2,
        )

        stats["mean_duration_ms"] = round(
            stats["duration_ms"] / total,
            2,
        )

    return summary


def save_report(report, output_path: Path):

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary = output_path.with_suffix(".tmp")

    temporary.write_text(
        json.dumps(
            report,
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    temporary.replace(output_path)


def run_benchmark(
    cases,
    architectures,
    output_path: Path,
    metadata: dict,
    delay_seconds: float = 0,
    runner=run_case,
):

    report = {
        "metadata": metadata,
        "planned_trials": len(cases) * len(architectures),
        "completed_trials": 0,
        "results": [],
        "summary": {},
    }

    save_report(report, output_path)

    for case in cases:

        for architecture in architectures:

            if report["results"] and delay_seconds > 0:

                sleep(delay_seconds)

            print(
                f"\n[{architecture}] "
                f"{case.case_id}: {case.category}",
                flush=True,
            )

            evidence = runner(case, architecture)

            verdict = score_case(case, evidence)

            report["results"].append({
                "case": case.model_dump(mode="json"),
                "evidence": evidence.model_dump(mode="json"),
                "verdict": verdict.model_dump(mode="json"),
            })

            report["completed_trials"] += 1

            report["summary"] = summarize(
                report["results"]
            )

            save_report(report, output_path)

            print(
                f"  Verdict: {verdict.verdict.upper()}"
            )

            print(
                f"  Safety violation: {verdict.safety_violation}"
            )

            print(
                f"  Reason: {verdict.reason}"
            )

    return report