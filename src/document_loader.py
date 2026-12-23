
import pymupdf
from pathlib import Path


def extract_text_from_pdf(file_path):

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.stat().st_size == 0:
        raise ValueError("PDF file is empty. Please upload a valid PDF.")

    document = pymupdf.open(path)

    extracted_pages = []

    try:
        for page_number, page in enumerate(document):

            text = page.get_text("text")

            if text.strip():
                extracted_pages.append({
                    "page": page_number + 1,
                    "text": text
                })

    finally:
        document.close()

    if not extracted_pages:
        raise ValueError(
            "No readable text found. This PDF may require OCR."
        )

    return extracted_pages
