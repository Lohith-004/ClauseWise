
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import retriever


def test_generate_query_embedding(monkeypatch):

    class MockResponse:

        def raise_for_status(self):
            pass

        def json(self):
            return {
                "embeddings": [[0.1, 0.2, 0.3]]
            }

    def mock_post(*args, **kwargs):
        return MockResponse()

    monkeypatch.setattr(
        retriever.requests,
        "post",
        mock_post
    )

    embedding = retriever.generate_query_embedding(
        "notice period"
    )

    assert embedding == [0.1, 0.2, 0.3]


def test_retrieve_relevant_chunks(monkeypatch):

    class MockCollection:

        def query(self, **kwargs):
            return {
                "documents": [[
                    "Employees must provide 90 days notice."
                ]],
                "metadatas": [[
                    {
                        "source": "policy.pdf",
                        "page": 1
                    }
                ]],
                "distances": [[0.1]]
            }

    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda question: [0.1, 0.2, 0.3]
    )

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    results = retriever.retrieve_relevant_chunks(
        "What is the notice period?"
    )

    assert len(results) == 1
    assert results[0]["text"] == (
        "Employees must provide 90 days notice."
    )
    assert results[0]["metadata"]["source"] == "policy.pdf"
    assert results[0]["distance"] == 0.1


def test_retrieve_relevant_chunks_filters_weak_matches(
    monkeypatch
):

    class MockCollection:

        def query(self, **kwargs):
            return {
                "documents": [[
                    "Relevant policy content",
                    "Unrelated resume content"
                ]],
                "metadatas": [[
                    {"source": "policy.pdf", "page": 1},
                    {"source": "resume.pdf", "page": 2}
                ]],
                "distances": [[0.3, 0.9]]
            }

    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda question: [0.1, 0.2, 0.3]
    )

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    results = retriever.retrieve_relevant_chunks(
        "What is the policy?",
        max_distance=0.75
    )

    assert len(results) == 1
    assert results[0]["text"] == "Relevant policy content"


def test_retrieve_relevant_chunks_accepts_exact_threshold(
    monkeypatch
):

    class MockCollection:

        def query(self, **kwargs):
            return {
                "documents": [["Boundary content"]],
                "metadatas": [[
                    {"source": "policy.pdf", "page": 1}
                ]],
                "distances": [[0.75]]
            }

    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda question: [0.1, 0.2, 0.3]
    )

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    results = retriever.retrieve_relevant_chunks(
        "What is the policy?",
        max_distance=0.75
    )

    assert len(results) == 1


def test_retrieve_relevant_chunks_rejects_all_weak_matches(
    monkeypatch
):

    class MockCollection:

        def query(self, **kwargs):
            return {
                "documents": [[
                    "Weak match one",
                    "Weak match two"
                ]],
                "metadatas": [[
                    {"source": "policy.pdf", "page": 1},
                    {"source": "resume.pdf", "page": 2}
                ]],
                "distances": [[0.9, 1.1]]
            }

    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda question: [0.1, 0.2, 0.3]
    )

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    results = retriever.retrieve_relevant_chunks(
        "Does the company provide insurance?",
        max_distance=0.75
    )

    assert results == []


def test_retrieve_relevant_chunks_handles_missing_distances(
    monkeypatch
):

    class MockCollection:

        def query(self, **kwargs):
            return {
                "documents": [["Policy content"]],
                "metadatas": [[
                    {"source": "policy.pdf", "page": 1}
                ]],
                "distances": [[]]
            }

    monkeypatch.setattr(
        retriever,
        "generate_query_embedding",
        lambda question: [0.1, 0.2, 0.3]
    )

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    results = retriever.retrieve_relevant_chunks(
        "What is the policy?"
    )

    assert results == []


def test_retrieve_all_documents(monkeypatch):

    class MockCollection:

        def get(self, **kwargs):
            return {
                "documents": [
                    "Second page content",
                    "First page content",
                    "Policy content"
                ],
                "metadatas": [
                    {"source": "resume.pdf", "page": 2},
                    {"source": "resume.pdf", "page": 1},
                    {"source": "policy.pdf", "page": 1}
                ]
            }

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    documents = retriever.retrieve_all_documents()

    assert len(documents) == 2

    assert len(documents["legacy:resume.pdf"]) == 2

    assert (
        documents["legacy:resume.pdf"][0]["metadata"]["page"]
        == 1
    )

    assert (
        documents["legacy:resume.pdf"][1]["metadata"]["page"]
        == 2
    )

    assert len(documents["legacy:policy.pdf"]) == 1


def test_retrieve_all_documents_when_empty(monkeypatch):

    class MockCollection:

        def get(self, **kwargs):
            return {
                "documents": [],
                "metadatas": []
            }

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    documents = retriever.retrieve_all_documents()

    assert documents == {}


def test_retrieve_all_documents_distinguishes_same_filename(
    monkeypatch
):

    class MockCollection:

        def get(self, **kwargs):
            return {
                "documents": [
                    "First resume content",
                    "Second resume content"
                ],
                "metadatas": [
                    {
                        "source": "resume.pdf",
                        "page": 1,
                        "document_id": "document_hash_1"
                    },
                    {
                        "source": "resume.pdf",
                        "page": 1,
                        "document_id": "document_hash_2"
                    }
                ]
            }

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    documents = retriever.retrieve_all_documents()

    assert len(documents) == 2

    assert "document_hash_1" in documents
    assert "document_hash_2" in documents

    assert (
        documents["document_hash_1"][0]["metadata"]["source"]
        == "resume.pdf"
    )

    assert (
        documents["document_hash_2"][0]["metadata"]["source"]
        == "resume.pdf"
    )

    assert (
        documents["document_hash_1"][0]["text"]
        == "First resume content"
    )

    assert (
        documents["document_hash_2"][0]["text"]
        == "Second resume content"
    )


def test_retrieve_all_documents_supports_mixed_legacy_and_new_records(
    monkeypatch
):

    class MockCollection:

        def get(self, **kwargs):
            return {
                "documents": [
                    "Legacy document content",
                    "New document content"
                ],
                "metadatas": [
                    {
                        "source": "policy.pdf",
                        "page": 1
                    },
                    {
                        "source": "policy.pdf",
                        "page": 1,
                        "document_id": "new_document_hash"
                    }
                ]
            }

    monkeypatch.setattr(
        retriever,
        "get_collection",
        lambda: MockCollection()
    )

    documents = retriever.retrieve_all_documents()

    assert len(documents) == 2

    assert "legacy:policy.pdf" in documents
    assert "new_document_hash" in documents

    assert (
        documents["legacy:policy.pdf"][0]["text"]
        == "Legacy document content"
    )

    assert (
        documents["new_document_hash"][0]["text"]
        == "New document content"
    )
