
import sys
import hashlib
from pathlib import Path
from unittest.mock import Mock

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

import ingest


def test_ingest_pdf_success(tmp_path, monkeypatch):
    pdf_file = tmp_path / "sample.pdf"
    pdf_content = b"fake pdf content"
    pdf_file.write_bytes(pdf_content)

    expected_document_id = hashlib.sha256(
        pdf_content
    ).hexdigest()

    monkeypatch.setattr(
        ingest,
        "extract_text_from_pdf",
        lambda path: [
            {"text": "Employees receive 18 paid leaves.", "page": 1}
        ]
    )

    monkeypatch.setattr(
        ingest,
        "split_pages_into_chunks",
        lambda pages, chunk_size, chunk_overlap: [
            {"text": "Employees receive 18 paid leaves.", "page": 1}
        ]
    )

    monkeypatch.setattr(
        ingest,
        "generate_embeddings",
        lambda texts: [[0.1, 0.2, 0.3]]
    )

    stored = {}

    class MockCollection:
        def delete(self, **kwargs):
            stored["deleted"] = kwargs

    monkeypatch.setattr(
        ingest,
        "get_collection",
        lambda: MockCollection()
    )

    def mock_store_chunks(chunks, embeddings, source, document_id):
        stored["chunks"] = chunks
        stored["embeddings"] = embeddings
        stored["source"] = source
        stored["document_id"] = document_id

    monkeypatch.setattr(
        ingest,
        "store_chunks",
        mock_store_chunks
    )

    result = ingest.ingest_pdf(pdf_file)

    assert result["filename"] == "sample.pdf"
    assert result["document_id"] == expected_document_id
    assert result["pages"] == 1
    assert result["chunks"] == 1

    assert stored["source"] == "sample.pdf"
    assert stored["document_id"] == expected_document_id

    assert stored["deleted"] == {
        "where": {"document_id": expected_document_id}
    }

    assert len(stored["chunks"]) == 1


def test_ingest_pdf_file_not_found():
    with pytest.raises(FileNotFoundError):
        ingest.ingest_pdf("missing.pdf")


def test_ingest_pdf_invalid_extension(tmp_path):
    file_path = tmp_path / "document.txt"
    file_path.write_text("Not a PDF")

    with pytest.raises(ValueError, match="Only PDF files"):
        ingest.ingest_pdf(file_path)


def test_ingest_pdf_empty_content(tmp_path, monkeypatch):
    pdf_file = tmp_path / "empty.pdf"
    pdf_file.write_bytes(b"fake pdf")

    monkeypatch.setattr(
        ingest,
        "extract_text_from_pdf",
        lambda path: []
    )

    with pytest.raises(ValueError, match="No readable text"):
        ingest.ingest_pdf(pdf_file)


def test_ingest_pdf_no_chunks(tmp_path, monkeypatch):
    pdf_file = tmp_path / "no_chunks.pdf"
    pdf_file.write_bytes(b"fake pdf")

    monkeypatch.setattr(
        ingest,
        "extract_text_from_pdf",
        lambda path: [{"text": "Some text", "page": 1}]
    )

    monkeypatch.setattr(
        ingest,
        "split_pages_into_chunks",
        lambda *args, **kwargs: []
    )

    with pytest.raises(ValueError, match="No text chunks"):
        ingest.ingest_pdf(pdf_file)


def test_generate_document_id_same_content_same_id(tmp_path):
    file1 = tmp_path / "document1.pdf"
    file2 = tmp_path / "document2.pdf"

    file1.write_bytes(b"Same PDF content")
    file2.write_bytes(b"Same PDF content")

    id1 = ingest.generate_document_id(file1)
    id2 = ingest.generate_document_id(file2)

    assert id1 == id2


def test_generate_document_id_different_content_different_id(tmp_path):
    file1 = tmp_path / "document1.pdf"
    file2 = tmp_path / "document2.pdf"

    file1.write_bytes(b"First PDF content")
    file2.write_bytes(b"Second PDF content")

    id1 = ingest.generate_document_id(file1)
    id2 = ingest.generate_document_id(file2)

    assert id1 != id2


def test_generate_document_id_is_sha256(tmp_path):
    file_path = tmp_path / "sample.pdf"
    content = b"ClauseWise document"

    file_path.write_bytes(content)

    document_id = ingest.generate_document_id(file_path)

    assert len(document_id) == 64
    assert document_id == hashlib.sha256(content).hexdigest()


def test_ingest_pdf_preserves_original_filename(monkeypatch, tmp_path):
    pdf_path = tmp_path / "abc123.pdf"
    pdf_path.write_bytes(b"sample pdf content")

    monkeypatch.setattr(
        ingest,
        "extract_text_from_pdf",
        lambda path: [{"page": 1, "text": "Sample content"}]
    )

    monkeypatch.setattr(
        ingest,
        "split_pages_into_chunks",
        lambda *args, **kwargs: [{"page": 1, "text": "Sample content"}]
    )

    monkeypatch.setattr(
        ingest,
        "generate_embeddings",
        lambda texts: [[0.1, 0.2, 0.3]]
    )

    mock_collection = Mock()
    mock_collection.delete = Mock()

    monkeypatch.setattr(
        ingest,
        "get_collection",
        lambda: mock_collection
    )

    stored = {}

    def mock_store_chunks(chunks, embeddings, source, document_id):
        stored["source"] = source
        stored["document_id"] = document_id

    monkeypatch.setattr(
        ingest,
        "store_chunks",
        mock_store_chunks
    )

    result = ingest.ingest_pdf(
        pdf_path,
        source_name="company_policy.pdf"
    )

    assert result["filename"] == "company_policy.pdf"
    assert stored["source"] == "company_policy.pdf"