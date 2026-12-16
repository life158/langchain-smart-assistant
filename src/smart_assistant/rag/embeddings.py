"""DashScope Embedding 封装：将文本转换为向量。"""

from __future__ import annotations

import argparse
import os
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path

from dashscope import TextEmbedding
from dotenv import load_dotenv

from .loader import load_documents
from .splitter import split_documents


@dataclass
class DashScopeEmbedder:
    """使用 DashScope 文本向量模型生成 Embedding。"""

    api_key: str
    model: str = "text-embedding-v4"
    dimension: int = 1024
    batch_size: int = 10

    def embed_texts(
        self,
        texts: list[str],
        text_type: str,
    ) -> list[list[float]]:
        """批量生成文本向量。"""
        if text_type not in {"document", "query"}:
            raise ValueError("text_type 只能是 document 或 query。")

        if not texts:
            return []

        vectors: list[list[float]] = []

        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]

            response = TextEmbedding.call(
                model=self.model,
                input=batch,
                api_key=self.api_key,
                text_type=text_type,
                dimension=self.dimension,
                output_type="dense",
            )

            if response.status_code != HTTPStatus.OK:
                raise RuntimeError(
                    "Embedding 调用失败："
                    f"code={response.code}, "
                    f"message={response.message}, "
                    f"request_id={response.request_id}"
                )

            # API 可能不保证返回顺序，因此按 text_index 还原。
            embeddings = sorted(
                response.output["embeddings"],
                key=lambda item: item["text_index"],
            )

            batch_vectors = [item["embedding"] for item in embeddings]

            if len(batch_vectors) != len(batch):
                raise RuntimeError(
                    "Embedding 返回数量与输入数量不一致："
                    f"输入={len(batch)}，输出={len(batch_vectors)}"
                )

            vectors.extend(batch_vectors)

        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """为知识库文档生成向量。"""
        return self.embed_texts(texts, text_type="document")

    def embed_query(self, query: str) -> list[float]:
        """为用户问题生成检索向量。"""
        vectors = self.embed_texts([query], text_type="query")
        return vectors[0]


def create_embedder_from_env() -> DashScopeEmbedder:
    """从 .env 读取 Embedding 配置。"""
    load_dotenv()

    api_key = os.getenv("DASHSCOPE_API_KEY", "").strip()
    if not api_key:
        raise ValueError("未配置 DASHSCOPE_API_KEY。")

    model = os.getenv("EMBEDDING_MODEL", "text-embedding-v4")
    dimension = int(os.getenv("EMBEDDING_DIMENSION", "1024"))

    return DashScopeEmbedder(
        api_key=api_key,
        model=model,
        dimension=dimension,
    )


def main() -> None:
    """本地验证：读取文档、切分，并输出向量维度。"""
    project_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(description="测试 DashScope Embedding")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=project_root / "data" / "raw",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=80,
    )
    args = parser.parse_args()

    documents = load_documents(args.docs_dir)
    chunks = split_documents(
        documents,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    embedder = create_embedder_from_env()
    vectors = embedder.embed_documents([chunk.content for chunk in chunks])

    print(f"文档数：{len(documents)}")
    print(f"Chunk 数：{len(chunks)}")
    print(f"向量数：{len(vectors)}")
    print(f"向量维度：{len(vectors[0]) if vectors else 0}")

    if chunks and vectors:
        print("\n第一个 Chunk：")
        print(chunks[0].content[:120])

        print("\n第一个向量前 10 个数值：")
        print(vectors[0][:10])


if __name__ == "__main__":
    main()
