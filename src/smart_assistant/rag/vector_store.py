"""定义本地知识库的存储、加载与向量相似度查询能力。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .loader import Document


@dataclass(frozen=True)
class SearchResult:
    """一次知识库检索命中的分块及其余弦相似度。"""

    document: Document
    score: float


class LocalVectorStore:
    """保存文档、元数据和向量，并通过全量余弦相似度完成 Top-K 检索。

    注意：该实现适合学习、调试和小规模知识库。
    它会遍历全部向量，因此不是 FAISS、HNSW 等近似向量索引。
    """

    def __init__(
        self,
        documents: list[Document],
        vectors: list[list[float]] | np.ndarray,
    ) -> None:
        if not documents:
            raise ValueError("知识库不能为空。")

        raw_vectors = np.asarray(vectors, dtype=np.float32)

        if raw_vectors.ndim != 2:
            raise ValueError("vectors 必须是二维数组，形状应为 [文档数, 向量维度]。")

        if len(documents) != len(raw_vectors):
            raise ValueError("文档数量必须与向量数量一致。")

        self.documents = documents
        self.vectors = self._normalize_vectors(raw_vectors)

    @staticmethod
    def _normalize_vectors(vectors: np.ndarray) -> np.ndarray:
        """将每个向量归一化，便于后续用点积计算余弦相似度。"""
        float_vectors = np.asarray(vectors, dtype=np.float32)
        norms = np.linalg.norm(float_vectors, axis=1, keepdims=True)

        if np.any(norms == 0):
            raise ValueError("向量中存在零向量，无法计算余弦相似度。")

        return float_vectors / norms

    @property
    def dimension(self) -> int:
        """当前知识库中 Embedding 向量的维度。"""
        return int(self.vectors.shape[1])

    def save(self, store_path: str | Path) -> None:
        """将文档、元数据和向量持久化为本地 JSON 知识库文件。"""
        target_path = Path(store_path)
        target_path.parent.mkdir(parents=True, exist_ok=True)

        payload = {
            "version": 1,
            "dimension": self.dimension,
            "items": [
                {
                    "content": document.content,
                    "metadata": document.metadata,
                    "vector": vector.tolist(),
                }
                for document, vector in zip(self.documents, self.vectors, strict=True)
            ],
        }

        target_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @classmethod
    def load(cls, store_path: str | Path) -> LocalVectorStore:
        """从本地 JSON 文件恢复知识库。"""
        source_path = Path(store_path)

        if not source_path.exists():
            raise FileNotFoundError(
                f"未找到知识库文件：{source_path}。请先运行 indexer 构建知识库。"
            )

        payload = json.loads(source_path.read_text(encoding="utf-8"))
        items = payload.get("items", [])

        if not items:
            raise ValueError(f"知识库文件为空或格式错误：{source_path}")

        documents = [
            Document(
                content=item["content"],
                metadata=item.get("metadata", {}),
            )
            for item in items
        ]
        vectors = np.asarray([item["vector"] for item in items], dtype=np.float32)

        return cls(documents=documents, vectors=vectors)

    def search(self, query_vector: list[float], top_k: int = 4) -> list[SearchResult]:
        """按余弦相似度返回最相关的 Top-K 文档分块。"""
        if top_k <= 0:
            raise ValueError("top_k 必须大于 0。")

        query = np.asarray(query_vector, dtype=np.float32)

        if query.ndim != 1:
            raise ValueError("query_vector 必须是一维向量。")

        if len(query) != self.dimension:
            raise ValueError(f"查询向量维度为 {len(query)}，但知识库向量维度为 {self.dimension}。")

        query_norm = np.linalg.norm(query)
        if query_norm == 0:
            raise ValueError("查询向量不能是零向量。")

        normalized_query = query / query_norm

        # 已归一化的向量点积 = 余弦相似度。
        scores = self.vectors @ normalized_query
        result_count = min(top_k, len(self.documents))

        top_indices = np.argsort(scores)[::-1][:result_count]

        return [
            SearchResult(
                document=self.documents[index],
                score=float(scores[index]),
            )
            for index in top_indices
        ]
