from app.services.llm.llm_router import LLMRouter

router = LLMRouter()

test_questions = [
    "What is regulatory compliance?",
    "Explain this policy clause.",
    "Summarize this section.",
    "Compare two regulatory provisions.",
    "Identify conflicts between these policies.",
    "Analyse the implications of a regulatory amendment."
]

print("\n--- LLM ROUTING TEST ---")

for question in test_questions:
    provider_name, _ = router.select_provider(question)

    print(f"\nQuestion: {question}")
    print(f"Selected Provider: {provider_name}")
