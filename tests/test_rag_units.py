import json

import pytest

from smart_assistant.rag.eval_runner import load_cases, percentile, source_matches
from smart_assistant.rag.hybrid import hybrid_search, tokenize
from smart_assistant.rag.loader import Document
from smart_assistant.rag.vector_store import LocalVectorStore


def test_vector_store_returns_best_matching_document():
    documents = [
        Document(content="RAG 检索", metadata={"chunk_id": "rag"}),
        Document(content="工具调用", metadata={"chunk_id": "tool"}),
    ]
    store = LocalVectorStore(documents=documents, vectors=[[1.0, 0.0], [0.0, 1.0]])

    results = store.search(query_vector=[0.9, 0.1], top_k=1)

    assert results[0].document.metadata["chunk_id"] == "rag"


def test_hybrid_search_and_tokenization_work_without_model_api():
    documents = [
        Document(content="RAG retrieval evaluation", metadata={"chunk_id": "rag"}),
        Document(content="agent tool calling", metadata={"chunk_id": "tool"}),
    ]
    store = LocalVectorStore(documents=documents, vectors=[[1.0, 0.0], [0.0, 1.0]])

    results = hybrid_search(
        knowledge_store=store,
        query="RAG retrieval",
        query_vector=[1.0, 0.0],
        top_k=2,
        vector_weight=0.4,
    )

    assert "rag" in tokenize("RAG retrieval")
    assert results[0].document.metadata["chunk_id"] == "rag"
    assert len(results) == 2


def test_rag_case_helpers(tmp_path):
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        json.dumps(
            {
                "id": "case-001",
                "query": "什么是 RAG？",
                "expected_sources": ["text/rag.txt"],
                "expected_keywords": ["检索"],
            },
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    cases = load_cases(cases_path)

    assert cases[0].case_id == "case-001"
    assert source_matches("text/rag.txt", "raw/text/rag.txt")
    assert percentile([10.0, 20.0, 30.0], 0.95) == 20.0
    with pytest.raises(FileNotFoundError):
        load_cases(tmp_path / "missing.jsonl")
