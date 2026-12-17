from app.services.llm.gemini_provider import GeminiProvider

llm = GeminiProvider()

response = llm.generate(
    "Explain Retrieval-Augmented Generation in three simple sentences."
)

print("\n--- GEMINI RESPONSE ---")
print(response)
