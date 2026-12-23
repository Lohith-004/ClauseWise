
import sys
from pathlib import Path

import pymupdf
import pytest

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1] / "src")
)

from document_loader import extract_text_from_pdf


def create_test_pdf(file_path, pages):
    document = pymupdf.open()

    for text in pages:
        page = document.new_page()
        page.insert_text((50, 50), text)

    document.save(file_path)
    document.close()


def test_extract_text_from_valid_pdf(tmp_path):
    pdf_file = tmp_path / "sample.pdf"

    create_test_pdf(
        pdf_file,
        ["Employees receive 18 paid leaves."]
    )

    result = extract_text_from_pdf(pdf_file)

    assert len(result) == 1
    assert result[0]["page"] == 1
    assert "18 paid leaves" in result[0]["text"]


def test_extract_text_from_multiple_pages(tmp_path):
    pdf_file = tmp_path / "multiple.pdf"

    create_test_pdf(
        pdf_file,
        [
            "First page content.",
            "Second page content."
        ]
    )

    result = extract_text_from_pdf(pdf_file)

    assert len(result) == 2
    assert result[0]["page"] == 1
    assert result[1]["page"] == 2
    assert "First page" in result[0]["text"]
    assert "Second page" in result[1]["text"]


def test_extract_text_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_text_from_pdf("missing.pdf")


def test_extract_text_from_empty_pdf_file(tmp_path):
    pdf_file = tmp_path / "empty.pdf"
    pdf_file.write_bytes(b"")

    with pytest.raises(ValueError, match="PDF file is empty"):
        extract_text_from_pdf(pdf_file)


def test_extract_text_from_invalid_pdf(tmp_path):
    pdf_file = tmp_path / "invalid.pdf"
    pdf_file.write_text("This is not a valid PDF.")

    with pytest.raises(pymupdf.FileDataError):
        extract_text_from_pdf(pdf_file)



def test_extract_text_from_pdf_with_blank_page(tmp_path):
    pdf_file = tmp_path / "blank_page.pdf"

    document = pymupdf.open()

    page = document.new_page()
    page.insert_text((50, 50), "Readable content.")

    document.new_page()  # Blank second page

    document.save(pdf_file)
    document.close()

    result = extract_text_from_pdf(pdf_file)

    assert len(result) == 1
    assert result[0]["page"] == 1
    assert "Readable content" in result[0]["text"]

