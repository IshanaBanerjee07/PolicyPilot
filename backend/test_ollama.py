from app.services.llm.ollama_provider import OllamaProvider

llm = OllamaProvider()

response = llm.generate(
    "Explain Retrieval-Augmented Generation in three simple sentences."
)

print("\n--- OLLAMA RESPONSE ---")
print(response)
