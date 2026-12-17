from app.services.llm.llm_router import LLMRouter

class AnswerGenerator:

    def __init__(self):
        self.llm_router = LLMRouter()

    def generate_answer(self, query: str, context: str):

        prompt = f"""
You are PolicyPilot, an enterprise regulatory
and policy intelligence assistant.

Your task is to answer the user's question using
ONLY the evidence provided below.

STRICT INSTRUCTIONS:

1. Use only the supplied evidence.
2. Do not introduce facts from your pretrained knowledge.
3. Do not invent regulations, clauses, or obligations.
4. Cite supporting evidence using its evidence ID,
   such as [E1] or [E2].
5. If the evidence does not sufficiently answer
   the question, clearly state that.
6. If sources conflict, explain the conflict rather
   than choosing one without justification.
7. Write in clear, professional language.

RETRIEVED EVIDENCE:

{context}

USER QUESTION:

{query}

GENERATED ANSWER:
"""

        response = self.llm_router.generate(
            query=query,
            prompt=prompt
        )

        return response
