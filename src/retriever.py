
import requests

from vector_store import get_collection


EMBEDDING_URL = "http://localhost:11434/api/embed"
EMBEDDING_MODEL = "nomic-embed-text"


def generate_query_embedding(question):
    """
    Generate an embedding for the user's question using Ollama.
    """
    response = requests.post(
        EMBEDDING_URL,
        json={
            "model": EMBEDDING_MODEL,
            "input": question
        },
        timeout=120
    )

    response.raise_for_status()

    return response.json()["embeddings"][0]


def retrieve_relevant_chunks(question, top_k=3):
    """
    Retrieve the most relevant document chunks for a question.
    """
    query_embedding = generate_query_embedding(question)

    collection = get_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )

    retrieved_chunks = []

    documents = results.get("documents", [[]])[0]
    metadatas = results.get("metadatas", [[]])[0]

    for document, metadata in zip(documents, metadatas):

        if not document:
            continue

        retrieved_chunks.append({
            "text": document,
            "metadata": metadata or {}
        })

    return retrieved_chunks


def retrieve_all_documents():
    """
    Retrieve all stored chunks and group them by unique document ID.

    New documents:
        Grouped using document_id.

    Legacy documents:
        Grouped using their source filename.

    This prevents different PDFs with identical filenames
    from being merged.
    """
    collection = get_collection()

    results = collection.get(
        include=["documents", "metadatas"]
    )

    grouped_documents = {}

    documents = results.get("documents") or []
    metadatas = results.get("metadatas") or []

    for document, metadata in zip(documents, metadatas):

        metadata = metadata or {}

        if not document or not document.strip():
            continue

        source = metadata.get("source") or "Unknown document"

        document_id = metadata.get("document_id")

        # Use unique document ID for new records.
        # Fall back to filename for legacy records.
        group_key = (
            document_id
            if document_id
            else f"legacy:{source}"
        )

        if group_key not in grouped_documents:
            grouped_documents[group_key] = []

        grouped_documents[group_key].append({
            "text": document,
            "metadata": metadata
        })

    # Sort chunks within each document by page number.
    for document_key in grouped_documents:

        grouped_documents[document_key].sort(
            key=lambda chunk: (
                chunk["metadata"].get("page", 0)
            )
        )

    return grouped_documents
