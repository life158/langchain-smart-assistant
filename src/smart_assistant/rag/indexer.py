"""编排知识库构建流程：将原始文档切分、向量化，并保存到本地知识库。"""

from __future__ import annotations

import argparse
from pathlib import Path

from .embeddings import create_embedder_from_env
from .loader import load_documents
from .splitter import split_documents
from .vector_store import LocalVectorStore


def build_knowledge_store(
    docs_dir: str | Path,
    store_path: str | Path,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> LocalVectorStore:
    """将多格式原始文档构建为可持久化、可检索的本地知识库。

    流程：
    1. 加载 data/raw 中的 Markdown、TXT、PDF 和 Word 文档；
    2. 将文档切分为多个 Chunk；
    3. 调用 Embedding 模型，将 Chunk 转为向量；
    4. 保存文档、元数据和向量到 JSON 文件。
    """
    documents = load_documents(docs_dir)

    if not documents:
        raise ValueError(f"未在目录中找到受支持的知识库文档：{docs_dir}")

    chunks = split_documents(
        documents=documents,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    embedder = create_embedder_from_env()
    vectors = embedder.embed_documents([chunk.content for chunk in chunks])

    knowledge_store = LocalVectorStore(
        documents=chunks,
        vectors=vectors,
    )
    knowledge_store.save(store_path)

    return knowledge_store


def parse_args() -> argparse.Namespace:
    """解析构建本地知识库时的命令行参数。"""
    parser = argparse.ArgumentParser(description="将多格式文档构建为本地 RAG 知识库。")
    parser.add_argument(
        "--docs-dir",
        default="data/raw",
        help="原始文档所在目录，默认：data/raw",
    )
    parser.add_argument(
        "--store-path",
        default="data/vector_store/store.json",
        help="本地知识库存储路径，默认：data/vector_store/store.json",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="每个文本分块的最大字符数，默认：500",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=80,
        help="相邻文本分块的重叠字符数，默认：80",
    )
    return parser.parse_args()


def main() -> None:
    """构建知识库并输出构建结果。"""
    args = parse_args()

    knowledge_store = build_knowledge_store(
        docs_dir=args.docs_dir,
        store_path=args.store_path,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print("知识库构建完成。")
    print(f"文档分块数：{len(knowledge_store.documents)}")
    print(f"向量维度：{knowledge_store.dimension}")
    print(f"保存位置：{args.store_path}")


if __name__ == "__main__":
    main()
