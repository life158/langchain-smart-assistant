from types import SimpleNamespace

from smart_assistant.evaluation import EvalCase, build_report, score_case


def test_score_case_and_aggregate_report():
    case = EvalCase(
        case_id="calculator",
        input="计算 1+1",
        expected_tool="calculator",
        required_evidence=("2",),
        tags=("unit",),
    )
    messages = [
        SimpleNamespace(type="ai", content="", tool_calls=[{"name": "calculator"}]),
        SimpleNamespace(type="tool", content="1+1 = 2", tool_calls=[]),
        SimpleNamespace(
            type="ai",
            content="结果是 2",
            tool_calls=[],
            usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
        ),
    ]

    result = score_case(case, messages, latency_ms=100.0)
    report = build_report([result])

    assert result.task_completed is True
    assert result.final_answer == "结果是 2"
    assert report["summary"]["tool_selection_accuracy"] == 1.0
    assert report["summary"]["token_usage"]["total_tokens"] == 18
