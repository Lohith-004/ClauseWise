import chromadb
import vector_store


# Initialize persistent ChromaDB client
client = chromadb.PersistentClient(
    path="./chroma_db"
)


# Get or create the document collection
collection = client.get_or_create_collection(
    name="clausewise_documents",
    metadata={"hnsw:space": "cosine"}
)


def store_chunks(chunks, embeddings, source, document_id=None):
    """
    Store document chunks, embeddings and metadata.

    Uses document_id for unique chunk IDs when provided.
    """

    if not chunks:
        print("No chunks available to store.")
        return

    # Backward compatibility for existing callers and tests
    unique_id = document_id or source

    ids = [
        f"{unique_id}_chunk_{i}"
        for i in range(len(chunks))
    ]

    documents = [
        chunk["text"]
        for chunk in chunks
    ]

    metadatas = []

    for chunk in chunks:
        metadata = {
            "source": source,
            "page": chunk["page"]
        }

        if document_id:
            metadata["document_id"] = document_id

        metadatas.append(metadata)

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print(f"Stored {len(chunks)} chunks successfully!")


def get_collection():
    """Return the ChromaDB collection."""
    return collection


def get_document_sources():
    """Return unique document filenames stored in ChromaDB."""

    results = collection.get(
        include=["metadatas"]
    )

    sources = set()

    for metadata in results.get("metadatas", []):
        if metadata and metadata.get("source"):
            sources.add(metadata["source"])

    return sorted(sources)



def get_documents():
    """
    Return stored documents with their unique IDs and original filenames.
    Supports older records that don't have document IDs.
    """

    results = collection.get(
        include=["metadatas"]
    )

    documents = {}

    for metadata in results.get("metadatas", []):
        if not metadata:
            continue

        source = metadata.get("source")

        if not source:
            continue

        document_id = metadata.get("document_id")

        # Legacy records are identified by filename.
        key = document_id or f"legacy:{source}"

        documents[key] = {
            "document_id": document_id,
            "source": source
        }

    return sorted(
        documents.values(),
        key=lambda document: document["source"].lower()
    )



def delete_document(source, document_id=None):
    """
    Delete a document.

    If document_id is provided, delete only that exact document.
    Otherwise, delete documents matching the filename.
    """

    if document_id:
        collection.delete(
            where={"document_id": document_id}
        )
    else:
        collection.delete(
            where={"source": source}
        )

    print(f"Deleted document: {source}")


