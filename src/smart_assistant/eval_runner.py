"""CLI runner that executes the evaluation suite against the configured Agent."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from .agent import create_smart_assistant
from .config import Settings, configure_logging
from .evaluation import CaseResult, build_report, load_cases, score_case


def run_cases(agent, cases) -> list[CaseResult]:
    """Run independent cases to avoid cross-case conversation-memory leakage."""
    results: list[CaseResult] = []
    for case in cases:
        start = time.perf_counter()
        messages = []
        error = None
        try:
            response = agent.invoke(
                {"messages": [{"role": "user", "content": case.input}]},
                {"configurable": {"thread_id": f"eval-{uuid.uuid4()}"}},
            )
            messages = response.get("messages", [])
        except Exception as exc:  # noqa: BLE001 - persist all model/tool failures in the report.
            error = f"{type(exc).__name__}: {exc}"
        latency_ms = (time.perf_counter() - start) * 1000
        results.append(score_case(case, messages, latency_ms, error))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the LangChain Smart Assistant evaluation suite."
    )
    parser.add_argument("--cases", type=Path, default=Path("evals/cases.jsonl"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()

    cases = load_cases(args.cases)
    settings = Settings.from_env()
    configure_logging(settings.log_level)
    report = build_report(run_cases(create_smart_assistant(settings), cases))
    report["run"] = {
        "created_at": datetime.now(UTC).isoformat(),
        "model": settings.model_name,
        "temperature": settings.temperature,
        "cases_file": str(args.cases),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / f"evaluation-{datetime.now():%Y%m%d-%H%M%S}.json"
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    print(f"完整报告：{output_path}")
