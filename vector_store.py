
import requests
import chromadb

# Connect to Ollama
OLLAMA_URL = "http://localhost:11434/api/embed"

# Initialize ChromaDB
client = chromadb.PersistentClient(
    path="./chroma_db"
)

# Create or access collection
collection = client.get_or_create_collection(
    name="clausewise_documents"
)


def generate_embeddings(texts):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": "nomic-embed-text",
            "input": texts
        }
    )

    response.raise_for_status()

    return response.json()["embeddings"]


# Sample document chunks
documents = [
    "Employees must provide 90 days notice before resignation.",
    "Employees must complete all assigned responsibilities.",
    "Company assets must be returned on the final working day.",
    "Outstanding expenses must be settled before employee exit."
]

# Generate embeddings
embeddings = generate_embeddings(documents)

# Store documents and embeddings
collection.add(
    ids=[
        "chunk_001",
        "chunk_002",
        "chunk_003",
        "chunk_004"
    ],
    documents=documents,
    embeddings=embeddings,
    metadatas=[
        {"source": "company_policy.pdf", "page": 1},
        {"source": "company_policy.pdf", "page": 1},
        {"source": "company_policy.pdf", "page": 2},
        {"source": "company_policy.pdf", "page": 2}
    ]
)

print("Documents successfully stored!")
print("Total chunks:", collection.count())
