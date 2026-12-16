import requests

url = "http://localhost:11434/api/chat"
payload = {
    "model": "qwen2.5:1.5b",
    "messages": [
        {"role": "user", "content": "Explique en une phrase ce qu'est un logement immobilier."}
    ],
    "stream": False,
}

response = requests.post(url, json=payload, timeout=120)
response.raise_for_status()
result = response.json()
print(result["message"]["content"])
