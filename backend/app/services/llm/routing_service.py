from langchain_ollama import ChatOllama
from app.schemas.routing import RoutingDecision

class RoutingService:

    def __init__(self):
        self.llm = ChatOllama(
            model="llama3.2:3b",
            temperature=0
        ).with_structured_output(RoutingDecision)

    def classify_query(self, query: str):

        prompt = f"""
        You are an intelligent query router for an enterprise
        regulatory intelligence platform.

        Choose the appropriate model based on the reasoning
        required to answer the question.

        AVAILABLE PROVIDERS:

        1. OLLAMA
        Choose for:
        - Definitions and basic explanations.
        - Straightforward information extraction.
        - Simple summaries.
        - Direct factual questions.

        2. GEMINI
        Choose for:
        - Comparing multiple regulatory provisions.
        - Detecting conflicts between policies.
        - Cross-document reasoning.
        - Analysing regulatory amendments and implications.
        - Interpreting complex exceptions and dependencies.

        IMPORTANT RULES:
        - Judge the reasoning required, not question length.
        - Do not classify technical terminology alone as complex.
        - Return only a valid structured decision.
        - Keep the reason to one short sentence, preferably
        under 20 words.
        - The provider must match the complexity:
        SIMPLE = OLLAMA
        COMPLEX = GEMINI

        USER QUESTION:
        {query}
        """

        decision = self.llm.invoke(prompt)

        return decision
