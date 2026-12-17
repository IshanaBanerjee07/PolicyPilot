from app.services.llm.llm_router import LLMRouter

router = LLMRouter()

query = "What is regulatory compliance?"

prompt = """
You are PolicyPilot, an enterprise regulatory
intelligence assistant.

Explain regulatory compliance in simple terms.
Keep your answer concise.
"""

response = router.generate(
    query=query,
    prompt=prompt
)

print("\n--- LLM ORCHESTRATION RESULT ---")
print("Selected Provider:", response["model_provider"])
print("Complexity:", response["complexity"])
print("Routing Reason:", response["routing_reason"])

print("\n--- GENERATED ANSWER ---")
print(response["answer"])
