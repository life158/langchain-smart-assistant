"""将加载后的文档切分为适合 Embedding 与检索的文本块。"""

from __future__ import annotations

import argparse
from pathlib import Path

from .loader import Document, load_documents


def get_document_id(document: Document) -> str:
    """根据文件路径生成稳定的文档 ID。"""
    file_path = document.metadata.get("file_path", "document")
    return Path(file_path).stem


def split_document(
    document: Document,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """将一篇文档按字符切分为带重叠的多个 chunk。"""
    if chunk_size <= 0:
        raise ValueError("chunk_size 必须大于 0。")

    if chunk_overlap < 0:
        raise ValueError("chunk_overlap 不能小于 0。")

    if chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap 必须小于 chunk_size。")

    text = document.content.strip()

    if not text:
        return []

    document_id = get_document_id(document)
    chunks: list[Document] = []

    start = 0
    chunk_index = 0
    step = chunk_size - chunk_overlap

    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk_content = text[start:end].strip()

        # 只保存非空文本块
        if chunk_content:
            chunk_metadata = document.metadata.copy()
            chunk_metadata.update(
                {
                    "chunk_id": f"{document_id}-{chunk_index:03d}",
                    "chunk_index": str(chunk_index),
                    "char_start": str(start),
                    "char_end": str(end),
                }
            )

            chunks.append(
                Document(
                    content=chunk_content,
                    metadata=chunk_metadata,
                )
            )

            chunk_index += 1

        # 文档结尾时退出，避免最后一次出现无意义循环
        if end == len(text):
            break

        start += step

    return chunks


def split_documents(
    documents: list[Document],
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[Document]:
    """批量切分多篇文档。"""
    all_chunks: list[Document] = []

    for document in documents:
        chunks = split_document(
            document=document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
        all_chunks.extend(chunks)

    return all_chunks


def main() -> None:
    """本地验证入口：加载文档并打印切分结果。"""
    project_root = Path(__file__).resolve().parents[3]

    parser = argparse.ArgumentParser(description="切分 RAG 多格式文档")
    parser.add_argument(
        "--docs-dir",
        type=Path,
        default=project_root / "data" / "raw",
        help="原始文档目录",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=500,
        help="每个 chunk 最大字符数",
    )
    parser.add_argument(
        "--chunk-overlap",
        type=int,
        default=80,
        help="相邻 chunk 的重叠字符数",
    )
    args = parser.parse_args()

    documents = load_documents(args.docs_dir)
    chunks = split_documents(
        documents=documents,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
    )

    print(f"原始文档数：{len(documents)}")
    print(f"切分后 Chunk 数：{len(chunks)}\n")

    for chunk in chunks:
        print(f"Chunk ID：{chunk.metadata['chunk_id']}")
        print(f"字符范围：{chunk.metadata['char_start']} - {chunk.metadata['char_end']}")
        print(f"文件来源：{chunk.metadata['file_path']}")
        print("正文预览：")
        print(chunk.content[:200])
        print("-" * 60)


if __name__ == "__main__":
    main()
