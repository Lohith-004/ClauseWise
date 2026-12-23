
import sys
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import vector_store


def test_store_chunks_success(monkeypatch):
    mock_collection = Mock()
    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    chunks = [
        {"text": "First document chunk", "page": 1},
        {"text": "Second document chunk", "page": 2}
    ]

    embeddings = [
        [0.1, 0.2, 0.3],
        [0.4, 0.5, 0.6]
    ]

    vector_store.store_chunks(
        chunks,
        embeddings,
        "sample.pdf"
    )

    mock_collection.upsert.assert_called_once_with(
        ids=[
            "sample.pdf_chunk_0",
            "sample.pdf_chunk_1"
        ],
        documents=[
            "First document chunk",
            "Second document chunk"
        ],
        embeddings=embeddings,
        metadatas=[
            {"source": "sample.pdf", "page": 1},
            {"source": "sample.pdf", "page": 2}
        ]
    )


def test_store_chunks_empty_list(monkeypatch):
    mock_collection = Mock()
    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    vector_store.store_chunks(
        [],
        [],
        "sample.pdf"
    )

    mock_collection.upsert.assert_not_called()


def test_get_collection(monkeypatch):
    mock_collection = Mock()

    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    result = vector_store.get_collection()

    assert result is mock_collection


def test_get_document_sources(monkeypatch):
    mock_collection = Mock()

    mock_collection.get.return_value = {
        "metadatas": [
            {"source": "resume.pdf"},
            {"source": "policy.pdf"},
            {"source": "resume.pdf"},
            {"source": "notes.pdf"}
        ]
    }

    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    result = vector_store.get_document_sources()

    assert result == [
        "notes.pdf",
        "policy.pdf",
        "resume.pdf"
    ]

    mock_collection.get.assert_called_once_with(
        include=["metadatas"]
    )


def test_get_document_sources_handles_missing_metadata(monkeypatch):
    mock_collection = Mock()

    mock_collection.get.return_value = {
        "metadatas": [
            {"source": "policy.pdf"},
            None,
            {},
            {"other": "value"}
        ]
    }

    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    result = vector_store.get_document_sources()

    assert result == ["policy.pdf"]


def test_delete_document(monkeypatch):
    mock_collection = Mock()

    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    vector_store.delete_document("sample.pdf")

    mock_collection.delete.assert_called_once_with(
        where={"source": "sample.pdf"}
    )


def test_same_filename_different_document_ids_coexist(monkeypatch):
    mock_collection = Mock()

    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    chunks = [
        {"text": "Document content", "page": 1}
    ]

    embeddings = [[0.1, 0.2, 0.3]]

    vector_store.store_chunks(
        chunks,
        embeddings,
        "company_policy.pdf",
        "hash_document_one"
    )

    first_call = mock_collection.upsert.call_args

    vector_store.store_chunks(
        chunks,
        embeddings,
        "company_policy.pdf",
        "hash_document_two"
    )

    second_call = mock_collection.upsert.call_args

    assert first_call.kwargs["ids"] == [
        "hash_document_one_chunk_0"
    ]

    assert second_call.kwargs["ids"] == [
        "hash_document_two_chunk_0"
    ]

    assert first_call.kwargs["metadatas"][0]["document_id"] == "hash_document_one"
    assert second_call.kwargs["metadatas"][0]["document_id"] == "hash_document_two"


def test_delete_document_by_document_id(monkeypatch):
    mock_collection = Mock()

    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    vector_store.delete_document(
        "company_policy.pdf",
        document_id="hash_document_one"
    )

    mock_collection.delete.assert_called_once_with(
        where={"document_id": "hash_document_one"}
    )



def test_get_documents_distinguishes_same_filename(monkeypatch):
    mock_collection = Mock()

    mock_collection.get.return_value = {
        "metadatas": [
            {
                "source": "company_policy.pdf",
                "document_id": "hash_one"
            },
            {
                "source": "company_policy.pdf",
                "document_id": "hash_two"
            }
        ]
    }

    monkeypatch.setattr(
        vector_store,
        "collection",
        mock_collection
    )

    result = vector_store.get_documents()

    assert len(result) == 2

    assert result[0]["source"] == "company_policy.pdf"
    assert result[1]["source"] == "company_policy.pdf"

    assert {
        document["document_id"] for document in result
    } == {"hash_one", "hash_two"}

