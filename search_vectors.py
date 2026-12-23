
import requests
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")

collection = client.get_collection(
    name="clausewise_documents"
)


def generate_embedding(text):

    response = requests.post(
        "http://localhost:11434/api/embed",
        json={
            "model": "nomic-embed-text",
            "input": text
        }
    )

    response.raise_for_status()

    return response.json()["embeddings"][0]


question = "How much notice is required before leaving the company?"

query_vector = generate_embedding(question)

results = collection.query(
    query_embeddings=[query_vector],
    n_results=2
)

print("\nUSER QUESTION:")
print(question)

print("\nRETRIEVED DOCUMENTS:")

for document, metadata, distance in zip(
    results["documents"][0],
    results["metadatas"][0],
    results["distances"][0]
):

    print("\nDocument:", document)
    print("Metadata:", metadata)
    print("Distance:", distance)
