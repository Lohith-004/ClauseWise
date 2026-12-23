
import hashlib
from pathlib import Path

from document_loader import extract_text_from_pdf
from text_splitter import split_pages_into_chunks
from embeddings import generate_embeddings
from vector_store import store_chunks, get_collection


def generate_document_id(file_path):
    """
    Generate a unique, deterministic ID from PDF contents.
    """
    sha256 = hashlib.sha256()

    with open(file_path, "rb") as pdf_file:
        for block in iter(lambda: pdf_file.read(8192), b""):
            sha256.update(block)

    return sha256.hexdigest()


def ingest_pdf(file_path, source_name=None):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"PDF not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    print("1. Extracting PDF text...")

    pages = extract_text_from_pdf(str(file_path))

    if not pages:
        raise ValueError("No readable text found in PDF")

    print("2. Splitting document into chunks...")

    chunks = split_pages_into_chunks(
        pages,
        chunk_size=500,
        chunk_overlap=100
    )

    if not chunks:
        raise ValueError("No text chunks generated")

    print("Total chunks:", len(chunks))

    print("3. Generating embeddings...")

    texts = [chunk["text"] for chunk in chunks]

    embeddings = generate_embeddings(texts)

    print("4. Updating ChromaDB...")

    collection = get_collection()

    document_id = generate_document_id(file_path)
    source = source_name or file_path.name

    # Replace chunks if this exact PDF was already ingested.
    collection.delete(
        where={"document_id": document_id}
    )

    store_chunks(
        chunks,
        embeddings,
        source,
        document_id
    )

    print("PDF ingestion completed!")

    return {
        "filename": source,
        "document_id": document_id,
        "pages": len(pages),
        "chunks": len(chunks)
    }


if __name__ == "__main__":

    result = ingest_pdf(
        "data/sample_documents/sample.pdf"
    )

    print("\nIngestion Summary:")
    print(result)
