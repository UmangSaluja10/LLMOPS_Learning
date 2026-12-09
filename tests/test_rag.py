from pathlib import Path

from langchain_core.documents import Document

import rag


class FakeVectorStore:
    """Stands in for FAISS so tests don't download an embeddings model."""

    def __init__(self, docs):
        self.docs = docs

    def similarity_search(self, query, k=3):
        return self.docs[:k]


def make_docs():
    return [
        Document(page_content="Refunds within 30 days.", metadata={"source": "data/policies/refund_policy.txt"}),
        Document(page_content="Returns need a receipt.", metadata={"source": "data/policies/return_policy.txt"}),
        Document(page_content="Shipping takes 5 days.", metadata={"source": "data/policies/shipping_policy.txt"}),
    ]


def test_policy_documents_exist():
    files = list(Path(rag.DATA_PATH).glob("*.txt"))
    assert files, "expected policy .txt files in data/policies"


def test_retrieve_documents_respects_top_k():
    store = FakeVectorStore(make_docs())
    assert len(rag.retrieve_documents(store, "refund", top_k=2)) == 2


def test_get_context_includes_all_top_k_sources():
    store = FakeVectorStore(make_docs())
    context, sources = rag.get_context(store, "refund", top_k=3)
    assert sources == ["refund_policy.txt", "return_policy.txt", "shipping_policy.txt"]
    assert "Refunds within 30 days." in context
    assert "Shipping takes 5 days." in context
