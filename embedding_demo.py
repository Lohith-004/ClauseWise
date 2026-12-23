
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

result = response.json()

embeddings = result["embeddings"]

for sentence, embedding in zip(sentences, embeddings):
    print("\nSentence:", sentence)
    print("Vector dimensions:", len(embedding))
    print("First 5 values:", embedding[:5])
