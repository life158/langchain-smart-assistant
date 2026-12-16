"""RAG 检索专项评测：计算 Recall@K、关键词覆盖率与检索延迟。"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from .retriever import (
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_VECTOR_WEIGHT,
    retrieve,
)


@dataclass(frozen=True)
class RAGEvalCase:
    """一条 RAG 检索评测样本。"""

    case_id: str
    query: str
    expected_sources: list[str]
    expected_keywords: list[str]


def normalize_path(path: str) -> str:
    """统一路径格式，避免 Windows 反斜杠影响匹配。"""
    return path.replace("\\", "/").strip().lower()


def load_cases(cases_path: str | Path) -> list[RAGEvalCase]:
    """从 JSONL 文件读取 RAG 测试集。"""
    path = Path(cases_path)

    if not path.exists():
        raise FileNotFoundError(f"未找到测试集文件：{path}")

    cases: list[RAGEvalCase] = []

    for line_number, line in enumerate(
        path.read_text(encoding="utf-8").splitlines(),
        start=1,
    ):
        if not line.strip():
            continue

        try:
            data = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"第 {line_number} 行不是合法 JSON。") from exc

        required_fields = {"id", "query", "expected_sources", "expected_keywords"}
        missing_fields = required_fields - data.keys()

        if missing_fields:
            raise ValueError(f"第 {line_number} 行缺少字段：{', '.join(sorted(missing_fields))}")

        cases.append(
            RAGEvalCase(
                case_id=str(data["id"]),
                query=str(data["query"]),
                expected_sources=list(data["expected_sources"]),
                expected_keywords=list(data["expected_keywords"]),
            )
        )

    if not cases:
        raise ValueError("测试集为空。")

    return cases


def source_matches(expected_source: str, retrieved_source: str) -> bool:
    """判断期望资料是否被召回。

    支持完整路径、相对路径和文件名后缀匹配。
    """
    expected = normalize_path(expected_source)
    retrieved = normalize_path(retrieved_source)

    return retrieved == expected or retrieved.endswith(expected)


def percentile(values: list[float], ratio: float) -> float:
    """计算简单百分位数。"""
    if not values:
        return 0.0

    sorted_values = sorted(values)
    index = min(
        int((len(sorted_values) - 1) * ratio),
        len(sorted_values) - 1,
    )
    return sorted_values[index]


def evaluate_case(
    case: RAGEvalCase,
    store_path: str | Path,
    top_k: int,
    retrieval_mode: str,
    vector_weight: float,
) -> dict[str, Any]:
    """执行一条检索评测样本。"""
    start_time = time.perf_counter()

    results = retrieve(
        query=case.query,
        store_path=store_path,
        top_k=top_k,
        mode=retrieval_mode,
        vector_weight=vector_weight,
    )

    latency_ms = (time.perf_counter() - start_time) * 1000

    retrieved_sources = [result.document.metadata.get("file_path", "") for result in results]

    matched_sources = [
        expected_source
        for expected_source in case.expected_sources
        if any(
            source_matches(expected_source, retrieved_source)
            for retrieved_source in retrieved_sources
        )
    ]

    merged_content = "\n".join(result.document.content for result in results).lower()

    matched_keywords = [
        keyword for keyword in case.expected_keywords if keyword.lower() in merged_content
    ]

    source_recall = (
        len(matched_sources) / len(case.expected_sources) if case.expected_sources else 1.0
    )

    keyword_coverage = (
        len(matched_keywords) / len(case.expected_keywords) if case.expected_keywords else 1.0
    )

    return {
        "id": case.case_id,
        "query": case.query,
        "latency_ms": round(latency_ms, 2),
        "retrieved_sources": retrieved_sources,
        "matched_sources": matched_sources,
        "missing_sources": [
            source for source in case.expected_sources if source not in matched_sources
        ],
        "source_recall_at_k": round(source_recall, 4),
        "recall_at_k_hit": bool(matched_sources),
        "keyword_coverage": round(keyword_coverage, 4),
        "matched_keywords": matched_keywords,
        "missing_keywords": [
            keyword for keyword in case.expected_keywords if keyword not in matched_keywords
        ],
    }


def build_report(
    case_results: list[dict[str, Any]],
    cases_path: str | Path,
    store_path: str | Path,
    top_k: int,
    retrieval_mode: str,
    vector_weight: float,
) -> dict[str, Any]:
    """汇总全部样本的评测指标。"""
    latencies = [result["latency_ms"] for result in case_results]

    return {
        "summary": {
            "cases": len(case_results),
            "top_k": top_k,
            "recall_at_k": round(
                sum(result["recall_at_k_hit"] for result in case_results) / len(case_results),
                4,
            ),
            "mean_source_recall_at_k": round(
                statistics.mean(result["source_recall_at_k"] for result in case_results),
                4,
            ),
            "mean_keyword_coverage": round(
                statistics.mean(result["keyword_coverage"] for result in case_results),
                4,
            ),
            "latency_ms": {
                "p50": round(percentile(latencies, 0.50), 2),
                "p95": round(percentile(latencies, 0.95), 2),
                "mean": round(statistics.mean(latencies), 2),
            },
        },
        "config": {
            "cases_path": str(cases_path),
            "store_path": str(store_path),
            "retrieval_mode": retrieval_mode,
            "vector_weight": vector_weight,
        },
        "results": case_results,
    }


def parse_args() -> argparse.Namespace:
    """解析命令行参数。"""
    parser = argparse.ArgumentParser(description="运行 RAG 检索评测。")
    parser.add_argument(
        "--cases-path",
        default="evals/rag_cases.jsonl",
        help="RAG 测试集 JSONL 路径。",
    )
    parser.add_argument(
        "--store-path",
        default="data/vector_store/store.json",
        help="本地知识库文件路径。",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="每个问题召回的文档数量。",
    )
    parser.add_argument(
        "--report-dir",
        default="reports",
        help="评测报告输出目录。",
    )
    parser.add_argument(
        "--retrieval-mode",
        choices=["vector", "hybrid"],
        default=DEFAULT_RETRIEVAL_MODE,
        help="检索模式：hybrid 为默认混合检索，vector 为纯向量基线。",
    )
    parser.add_argument(
        "--vector-weight",
        type=float,
        default=DEFAULT_VECTOR_WEIGHT,
        help="混合检索中向量排序的权重，默认为 0.4。",
    )
    return parser.parse_args()


def main() -> None:
    """运行 RAG 检索评测并保存 JSON 报告。"""
    args = parse_args()

    cases = load_cases(args.cases_path)

    case_results = [
        evaluate_case(
            case=case,
            store_path=args.store_path,
            top_k=args.top_k,
            retrieval_mode=args.retrieval_mode,
            vector_weight=args.vector_weight,
        )
        for case in cases
    ]

    report = build_report(
        case_results=case_results,
        cases_path=args.cases_path,
        store_path=args.store_path,
        top_k=args.top_k,
        retrieval_mode=args.retrieval_mode,
        vector_weight=args.vector_weight,
    )

    report_directory = Path(args.report_dir)
    report_directory.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    report_path = report_directory / f"rag-evaluation-{timestamp}.json"

    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    summary = report["summary"]

    print("RAG 评测完成。")
    print(f"测试样本数：{summary['cases']}")
    print(f"Recall@{summary['top_k']}：{summary['recall_at_k']:.2%}")
    print(f"平均资料召回率：{summary['mean_source_recall_at_k']:.2%}")
    print(f"平均关键词覆盖率：{summary['mean_keyword_coverage']:.2%}")
    print(f"P50 检索延迟：{summary['latency_ms']['p50']:.2f} ms")
    print(f"P95 检索延迟：{summary['latency_ms']['p95']:.2f} ms")
    print(f"报告位置：{report_path}")


if __name__ == "__main__":
    main()
