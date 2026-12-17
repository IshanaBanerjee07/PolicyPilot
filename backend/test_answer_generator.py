from app.services.rag.answer_generator import AnswerGenerator

generator = AnswerGenerator()

query = "What are the main types of machine learning?"

context = """
[E1]
Section: Main Types of Machine Learning
Content:
Supervised learning uses labelled examples.
Unsupervised learning uses data without supplied labels.
Reinforcement learning trains an agent using rewards and penalties.
Document ID: test_document_001
Page Numbers: 1
"""

response = generator.generate_answer(
    query=query,
    context=context
)

print("\n--- ANSWER ---")
print(response["answer"])

print("\n--- MODEL ROUTING ---")
print("Provider:", response["model_provider"])
print("Complexity:", response["complexity"])
print("Reason:", response["routing_reason"])
