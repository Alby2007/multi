from llm.client import complete, is_available

print("Ollama available:", is_available())

result = complete(
    system="You are a helpful assistant. Output only JSON, no markdown.",
    user='Return this exact JSON: [{"time": "07:00", "action": "wake up", "area": "test", "subarea": "bedroom"}]',
    max_tokens=100
)
print("Raw output:")
print(repr(result))
