"""统一加载本地 Markdown、TXT、PDF 与 Word 文档。"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path

from docx import Document as WordDocument
from pypdf import PdfReader


@dataclass(frozen=True)
class Document:
    """供后续切分、向量化和检索使用的统一文档结构。"""

    content: str
    metadata: dict[str, str]


SUPPORTED_EXTENSIONS = {".md", ".txt", ".pdf", ".docx"}


def parse_front_matter(text: str) -> tuple[dict[str, str], str]:
    """解析文本开头的 YAML 风格元数据块。"""
    lines = text.splitlines()

    if not lines or lines[0].strip() != "---":
        return {}, text

    for index in range(1, len(lines)):
        if lines[index].strip() == "---":
            metadata: dict[str, str] = {}

            for item in lines[1:index]:
                if ":" not in item:
                    continue

                key, value = item.split(":", maxsplit=1)
                metadata[key.strip()] = value.strip()

            content = "\n".join(lines[index + 1 :]).strip()
            return metadata, content

    return {}, text


def build_metadata(
    file_path: Path,
    root_directory: Path,
    file_type: str,
    extra_metadata: dict[str, str] | None = None,
) -> dict[str, str]:
    """构建所有文档共用的元数据。"""
    relative_path = file_path.relative_to(root_directory).as_posix()

    metadata = {
        "title": file_path.stem,
        "source": "本地知识库文件",
        "file_path": relative_path,
        "file_type": file_type,
    }

    if extra_metadata:
        metadata.update(extra_metadata)

    return metadata


def load_text_document(file_path: Path, root_directory: Path) -> list[Document]:
    """加载 Markdown 或 TXT 文档，并解析可选的开头元数据。"""
    raw_text = file_path.read_text(encoding="utf-8")
    front_matter, content = parse_front_matter(raw_text)

    if not content.strip():
        return []

    metadata = build_metadata(
        file_path=file_path,
        root_directory=root_directory,
        file_type=file_path.suffix.lower().lstrip("."),
        extra_metadata=front_matter,
    )

    return [Document(content=content, metadata=metadata)]


def load_pdf_document(file_path: Path, root_directory: Path) -> list[Document]:
    """按页提取 PDF 文本，并将页码写入元数据。"""
    reader = PdfReader(str(file_path))
    documents: list[Document] = []

    for page_index, page in enumerate(reader.pages, start=1):
        content = (page.extract_text() or "").strip()

        if not content:
            continue

        metadata = build_metadata(
            file_path=file_path,
            root_directory=root_directory,
            file_type="pdf",
            extra_metadata={"page_number": str(page_index)},
        )
        documents.append(Document(content=content, metadata=metadata))

    return documents


def load_word_document(file_path: Path, root_directory: Path) -> list[Document]:
    """提取 Word 文档中的段落和表格文本。"""
    word_document = WordDocument(str(file_path))
    sections: list[str] = []

    paragraphs = [
        paragraph.text.strip() for paragraph in word_document.paragraphs if paragraph.text.strip()
    ]
    if paragraphs:
        sections.append("\n".join(paragraphs))

    for table_index, table in enumerate(word_document.tables, start=1):
        rows: list[str] = []

        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))

        if rows:
            sections.append(f"表格 {table_index}：\n" + "\n".join(rows))

    content = "\n\n".join(sections).strip()

    if not content:
        return []

    metadata = build_metadata(
        file_path=file_path,
        root_directory=root_directory,
        file_type="docx",
    )

    return [Document(content=content, metadata=metadata)]


def load_documents(directory: str | Path) -> list[Document]:
    """递归加载目录下所有受支持格式的文档。"""
    root_directory = Path(directory)

    if not root_directory.exists():
        raise FileNotFoundError(f"文档目录不存在：{root_directory}")

    if not root_directory.is_dir():
        raise NotADirectoryError(f"路径不是目录：{root_directory}")

    documents: list[Document] = []

    for file_path in sorted(root_directory.rglob("*")):
        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        if extension not in SUPPORTED_EXTENSIONS:
            continue

        if extension in {".md", ".txt"}:
            documents.extend(load_text_document(file_path, root_directory))
        elif extension == ".pdf":
            documents.extend(load_pdf_document(file_path, root_directory))
        elif extension == ".docx":
            documents.extend(load_word_document(file_path, root_directory))

    return documents


def main() -> None:
    """在命令行预览已加载的文档内容和元数据。"""
    parser = argparse.ArgumentParser(description="加载本地多格式 RAG 文档。")
    parser.add_argument(
        "--docs-dir",
        default="data/raw",
        help="原始文档目录，默认：data/raw",
    )
    args = parser.parse_args()

    documents = load_documents(args.docs_dir)

    print(f"成功加载 {len(documents)} 个文档单元。")

    for index, document in enumerate(documents, start=1):
        preview = document.content[:500].replace("\n", " ")
        print(f"\n[{index}] {document.metadata}")
        print(f"内容预览：{preview}")


if __name__ == "__main__":
    main()
