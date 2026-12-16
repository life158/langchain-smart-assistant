"""融合 BM25 关键词检索与向量检索结果。"""

from __future__ import annotations

import logging
import re
from collections import defaultdict

import jieba
import numpy as np
from rank_bm25 import BM25Okapi

from .loader import Document
from .vector_store import LocalVectorStore, SearchResult

jieba.setLogLevel(logging.WARNING)

TOKEN_PATTERN = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]+")


def tokenize(text: str) -> list[str]:
    """使用搜索模式切分中英文文本，供 BM25 检索使用。"""
    return [
        token.casefold() for token in jieba.lcut_for_search(text) if TOKEN_PATTERN.fullmatch(token)
    ]


def document_key(document: Document) -> str:
    """为每个文本分块生成稳定的唯一标识。"""
    metadata = document.metadata

    return metadata.get(
        "chunk_id",
        (
            f"{metadata.get('file_path', '')}:"
            f"{metadata.get('char_start', '')}:"
            f"{metadata.get('char_end', '')}"
        ),
    )


def hybrid_search(
    knowledge_store: LocalVectorStore,
    query: str,
    query_vector: list[float],
    top_k: int,
    vector_weight: float = 0.6,
    rrf_k: int = 60,
) -> list[SearchResult]:
    """以 RRF 融合向量排序与 BM25 关键词排序。"""
    if not 0.0 <= vector_weight <= 1.0:
        raise ValueError("vector_weight 必须在 0 到 1 之间。")

    if rrf_k <= 0:
        raise ValueError("rrf_k 必须大于 0。")

    query_tokens = tokenize(query)

    # 问题无法切分为有效词时，退化为纯向量检索。
    if not query_tokens:
        return knowledge_store.search(query_vector, top_k)

    corpus_tokens = [
        tokenize(document.content) or ["empty"] for document in knowledge_store.documents
    ]
    bm25 = BM25Okapi(corpus_tokens)
    bm25_scores = np.asarray(bm25.get_scores(query_tokens), dtype=np.float32)

    # 所有关键词得分均为 0 时，BM25 无法提供额外信息。
    if not np.any(bm25_scores > 0):
        return knowledge_store.search(query_vector, top_k)

    # 当前本地知识库规模较小，因此获取全部向量排序结果再进行融合。
    vector_results = knowledge_store.search(
        query_vector=query_vector,
        top_k=len(knowledge_store.documents),
    )

    vector_rank: dict[str, int] = {}
    vector_score: dict[str, float] = {}

    for rank, result in enumerate(vector_results, start=1):
        key = document_key(result.document)
        vector_rank[key] = rank
        vector_score[key] = result.score

    keyword_order = np.argsort(bm25_scores)[::-1]
    keyword_rank = {
        document_key(knowledge_store.documents[index]): rank
        for rank, index in enumerate(keyword_order, start=1)
    }

    keyword_weight = 1.0 - vector_weight
    fused_scores: dict[str, float] = defaultdict(float)

    for key, rank in vector_rank.items():
        fused_scores[key] += vector_weight / (rrf_k + rank)

    for key, rank in keyword_rank.items():
        fused_scores[key] += keyword_weight / (rrf_k + rank)

    results = [
        SearchResult(
            document=document,
            score=fused_scores[document_key(document)],
        )
        for document in knowledge_store.documents
    ]

    results.sort(key=lambda result: result.score, reverse=True)
    return results[:top_k]
