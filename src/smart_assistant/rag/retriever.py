"""将用户问题转换为向量，并从本地知识库召回相关文档分块。"""

from __future__ import annotations

import argparse
from pathlib import Path

from .embeddings import create_embedder_from_env
from .hybrid import hybrid_search
from .vector_store import LocalVectorStore, SearchResult

DEFAULT_RETRIEVAL_MODE = "hybrid"
DEFAULT_VECTOR_WEIGHT = 0.4


def retrieve(
    query: str,
    store_path: str | Path,
    top_k: int = 4,
    mode: str = DEFAULT_RETRIEVAL_MODE,
    vector_weight: float = DEFAULT_VECTOR_WEIGHT,
) -> list[SearchResult]:
    """从本地知识库中召回与问题最相关的 Top-K 文本分块。

    mode:
        vector：仅使用向量相似度检索，作为基线。
        hybrid：融合向量检索与 BM25 关键词检索。
    """
    cleaned_query = query.strip()

    if not cleaned_query:
        raise ValueError("查询问题不能为空。")

    if top_k <= 0:
        raise ValueError("top_k 必须大于 0。")

    if mode not in {"vector", "hybrid"}:
        raise ValueError("mode 仅支持 vector 或 hybrid。")

    knowledge_store = LocalVectorStore.load(store_path)
    embedder = create_embedder_from_env()
    query_vector = embedder.embed_query(cleaned_query)

    if mode == "vector":
        return knowledge_store.search(
            query_vector=query_vector,
            top_k=top_k,
        )

    return hybrid_search(
        knowledge_store=knowledge_store,
        query=cleaned_query,
        query_vector=query_vector,
        top_k=top_k,
        vector_weight=vector_weight,
    )


def parse_args() -> argparse.Namespace:
    """解析命令行检索参数。"""
    parser = argparse.ArgumentParser(description="从本地 RAG 知识库中检索相关文本分块。")
    parser.add_argument("--query", required=True, help="需要检索的用户问题。")
    parser.add_argument(
        "--store-path",
        default="data/vector_store/store.json",
        help="本地知识库文件路径。",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=4,
        help="返回最相关的文本分块数量。",
    )
    parser.add_argument(
        "--mode",
        choices=["vector", "hybrid"],
        default=DEFAULT_RETRIEVAL_MODE,
        help="检索模式：hybrid 为默认混合检索，vector 为纯向量基线。",
    )
    parser.add_argument(
        "--vector-weight",
        type=float,
        default=DEFAULT_VECTOR_WEIGHT,
        help="混合检索中向量排序的权重，默认 0.4。",
    )
    return parser.parse_args()


def main() -> None:
    """运行一次命令行检索，并展示召回结果。"""
    args = parse_args()

    results = retrieve(
        query=args.query,
        store_path=args.store_path,
        top_k=args.top_k,
        mode=args.mode,
        vector_weight=args.vector_weight,
    )

    score_name = "相似度" if args.mode == "vector" else "RRF 综合排序分"

    print(f"检索模式：{args.mode}")
    print(f"问题：{args.query}")
    print(f"召回结果数：{len(results)}")

    for rank, result in enumerate(results, start=1):
        metadata = result.document.metadata
        title = metadata.get("title", "未命名文档")
        file_path = metadata.get("file_path", "未知文件")

        print(f"\n[{rank}] {score_name}：{result.score:.4f}")
        print(f"标题：{title}")
        print(f"文件：{file_path}")
        print(f"内容：{result.document.content}")


if __name__ == "__main__":
    main()
