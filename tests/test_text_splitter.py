
import sys
from pathlib import Path

import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from text_splitter import split_pages_into_chunks


def test_split_text_into_chunks():
    pages = [
        {
            "text": "A" * 1200,
            "page": 1
        }
    ]

    chunks = split_pages_into_chunks(
        pages,
        chunk_size=500,
        chunk_overlap=100
    )

    assert len(chunks) == 3
    assert len(chunks[0]["text"]) == 500
    assert len(chunks[1]["text"]) == 500
    assert len(chunks[2]["text"]) == 400


def test_chunk_overlap():
    pages = [
        {
            "text": "A" * 1000,
            "page": 1
        }
    ]

    chunks = split_pages_into_chunks(
        pages,
        chunk_size=500,
        chunk_overlap=100
    )

    assert chunks[0]["text"][-100:] == chunks[1]["text"][:100]


def test_chunks_preserve_page_numbers():
    pages = [
        {"text": "First page content.", "page": 1},
        {"text": "Second page content.", "page": 2}
    ]

    chunks = split_pages_into_chunks(
        pages,
        chunk_size=500,
        chunk_overlap=100
    )

    assert chunks[0]["page"] == 1
    assert chunks[1]["page"] == 2


def test_empty_pages():
    chunks = split_pages_into_chunks([])

    assert chunks == []


def test_empty_page_text():
    pages = [
        {"text": "", "page": 1}
    ]

    chunks = split_pages_into_chunks(pages)

    assert chunks == []


def test_overlap_must_be_smaller_than_chunk_size():
    pages = [
        {"text": "Sample text", "page": 1}
    ]

    with pytest.raises(
        ValueError,
        match="Overlap must be smaller"
    ):
        split_pages_into_chunks(
            pages,
            chunk_size=100,
            chunk_overlap=100
        )
