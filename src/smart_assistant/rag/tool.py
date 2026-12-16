"""将 RAG 检索能力封装为可供 LangChain Agent 调用的工具。"""

from __future__ import annotations

from langchain_core.tools import tool

from .retriever import (
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_VECTOR_WEIGHT,
    retrieve,
)

DEFAULT_STORE_PATH = "data/vector_store/store.json"


def build_citation(metadata: dict[str, str]) -> str:
    """根据文档元数据生成可展示的来源引用。"""
    title = metadata.get("title", "未命名资料")
    file_path = metadata.get("file_path", "未知文件")
    page_number = metadata.get("page_number")

    citation_parts = [f"《{title}》", f"文件：{file_path}"]
    if page_number:
        citation_parts.append(f"第 {page_number} 页")

    return "（" + "；".join(citation_parts) + "）"


@tool
def rag_search(query: str, top_k: int = 4) -> str:
    """检索本地知识库，适用于回答项目文档、技术资料和内部知识相关的问题。

    Args:
        query: 用户的问题或待检索的关键词。
        top_k: 返回的相关文本分块数量，默认 4 条。

    Returns:
        包含原文片段、来源和相似度的检索结果。
    """
    try:
        results = retrieve(
            query=query,
            store_path=DEFAULT_STORE_PATH,
            top_k=top_k,
            mode=DEFAULT_RETRIEVAL_MODE,
            vector_weight=DEFAULT_VECTOR_WEIGHT,
        )
    except (FileNotFoundError, ValueError) as exc:
        return f"知识库当前不可用：{exc}"

    if not results:
        return "知识库中没有检索到相关内容。"

    formatted_results: list[str] = []

    for rank, result in enumerate(results, start=1):
        metadata = result.document.metadata
        citation = build_citation(metadata)

        formatted_results.append(
            f"【资料 {rank}】\n"
            f"引用标识：{citation}\n"
            f"RRF 综合排序分：{result.score:.4f}\n"
            f"原文：{result.document.content}"
        )

    return "\n\n".join(formatted_results)
