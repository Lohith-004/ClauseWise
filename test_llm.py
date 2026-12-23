
import requests

url = "http://localhost:11434/api/generate"

payload = {
    "model": "qwen2.5:3b",
    "prompt": "Explain RAG in simple terms.",
    "stream": False
}

response = requests.post(url, json=payload)

result = response.json()

print("AI RESPONSE:")
print(result["response"])
