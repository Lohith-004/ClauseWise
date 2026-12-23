
import requests
import numpy as np

url = "http://localhost:11434/api/embed"

sentences = [
    "I love Python programming",
    "I enjoy coding using Python",
    "The weather is very hot today"
]

payload = {
    "model": "nomic-embed-text",
    "input": sentences
}

response = requests.post(url, json=payload)
response.raise_for_status()

embeddings = np.array(response.json()["embeddings"])

def cosine_similarity(vector_a, vector_b):
    dot_product = np.dot(vector_a, vector_b)

    norm_a = np.linalg.norm(vector_a)
    norm_b = np.linalg.norm(vector_b)

    return dot_product / (norm_a * norm_b)

print("Similarity 1:", cosine_similarity(
    embeddings[0], embeddings[1]
))

print("Similarity 2:", cosine_similarity(
    embeddings[0], embeddings[2]
))
