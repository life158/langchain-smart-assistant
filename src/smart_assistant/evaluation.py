"""Framework-agnostic helpers for deterministic Agent evaluation."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class EvalCase:
    """One reproducible evaluation case."""

    case_id: str
    input: str
    expected_tool: str
    required_evidence: tuple[str, ...]
    tags: tuple[str, ...] = ()


@dataclass(frozen=True)
class CaseResult:
    case_id: str
    tags: tuple[str, ...]
    success: bool
    tool_selected: bool
    evidence_matched: bool
    task_completed: bool
    latency_ms: float
    tools_called: tuple[str, ...]
    final_answer: str
    error: str | None
    token_usage: dict[str, int]


def load_cases(path: Path) -> list[EvalCase]:
    """Load and validate newline-delimited JSON evaluation cases."""
    cases: list[EvalCase] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            raw = json.loads(line)
            cases.append(
                EvalCase(
                    case_id=str(raw["id"]),
                    input=str(raw["input"]),
                    expected_tool=str(raw["expected_tool"]),
                    required_evidence=tuple(str(item) for item in raw.get("required_evidence", [])),
                    tags=tuple(str(item) for item in raw.get("tags", [])),
                )
            )
        except (json.JSONDecodeError, KeyError, TypeError) as exc:
            raise ValueError(f"Invalid case at {path}:{line_number}") from exc
    if not cases:
        raise ValueError(f"No evaluation cases found in {path}")
    return cases


def _content(message: Any) -> str:
    content = getattr(message, "content", "")
    if isinstance(content, str):
        return content
    return json.dumps(content, ensure_ascii=False, default=str)


def extract_tool_calls(messages: Iterable[Any]) -> list[str]:
    """Collect tool names from LangChain AI messages without importing LangChain."""
    names: list[str] = []
    for message in messages:
        for call in getattr(message, "tool_calls", []) or []:
            if isinstance(call, Mapping) and call.get("name"):
                names.append(str(call["name"]))
    return names


def extract_final_answer(messages: Sequence[Any]) -> str:
    """Return the final non-tool-call AI message when possible."""
    for message in reversed(messages):
        role = getattr(message, "type", None) or getattr(message, "role", None)
        if role in {"ai", "assistant"} and not getattr(message, "tool_calls", None):
            return _content(message)
    return _content(messages[-1]) if messages else ""


def extract_token_usage(messages: Iterable[Any]) -> dict[str, int]:
    """Aggregate token fields exposed by different LangChain model integrations."""
    totals = {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0}
    aliases = {
        "input_tokens": ("input_tokens", "prompt_tokens"),
        "output_tokens": ("output_tokens", "completion_tokens"),
        "total_tokens": ("total_tokens",),
    }
    for message in messages:
        usage = getattr(message, "usage_metadata", None) or {}
        if not usage:
            response_metadata = getattr(message, "response_metadata", None) or {}
            usage = response_metadata.get("token_usage", response_metadata.get("usage", {}))
        if not isinstance(usage, Mapping):
            continue
        for target, keys in aliases.items():
            value = next((usage[key] for key in keys if isinstance(usage.get(key), int)), 0)
            totals[target] += value
    if totals["total_tokens"] == 0:
        totals["total_tokens"] = totals["input_tokens"] + totals["output_tokens"]
    return totals


def score_case(
    case: EvalCase, messages: Sequence[Any], latency_ms: float, error: str | None = None
) -> CaseResult:
    """Score one Agent execution against deterministic criteria."""
    tools_called = tuple(extract_tool_calls(messages))
    transcript = "\n".join(_content(message) for message in messages)
    tool_selected = case.expected_tool in tools_called
    evidence_matched = all(item in transcript for item in case.required_evidence)
    success = error is None
    return CaseResult(
        case_id=case.case_id,
        tags=case.tags,
        success=success,
        tool_selected=tool_selected,
        evidence_matched=evidence_matched,
        task_completed=success and tool_selected and evidence_matched,
        latency_ms=round(latency_ms, 2),
        tools_called=tools_called,
        final_answer=extract_final_answer(messages),
        error=error,
        token_usage=extract_token_usage(messages),
    )


def build_report(results: Sequence[CaseResult]) -> dict[str, Any]:
    """Build aggregate metrics for one evaluation run."""
    if not results:
        raise ValueError("Cannot build a report without results.")
    count = len(results)
    latencies = sorted(result.latency_ms for result in results)

    def rate(attribute: str) -> float:
        return round(sum(bool(getattr(result, attribute)) for result in results) / count, 4)

    def percentile(percent: float) -> float:
        index = max(0, math.ceil(percent * count) - 1)
        return latencies[index]

    token_usage = {
        key: sum(result.token_usage[key] for result in results)
        for key in ("input_tokens", "output_tokens", "total_tokens")
    }
    return {
        "summary": {
            "cases": count,
            "execution_success_rate": rate("success"),
            "tool_selection_accuracy": rate("tool_selected"),
            "evidence_match_rate": rate("evidence_matched"),
            "task_completion_rate": rate("task_completed"),
            "latency_ms": {
                "p50": percentile(0.5),
                "p95": percentile(0.95),
                "mean": round(sum(latencies) / count, 2),
            },
            "token_usage": token_usage,
        },
        "results": [asdict(result) for result in results],
    }
