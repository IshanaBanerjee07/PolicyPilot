from app.services.llm.routing_service import RoutingService
from app.services.llm.ollama_provider import OllamaProvider
from app.services.llm.gemini_provider import GeminiProvider

class LLMRouter:

    def __init__(self):
        self.routing_service = RoutingService()

        self.providers = {
            "ollama": OllamaProvider(),
            "gemini": GeminiProvider()
        }

    def generate(self, query: str, prompt: str):

        # Step 1: Classify the user query
        decision = self.routing_service.classify_query(query)

        # Step 2: Select the provider
        provider_name = decision.selected_provider.value
        provider = self.providers[provider_name]

        # Step 3: Generate the answer
        answer = provider.generate(prompt)

        # Step 4: Return answer and routing metadata
        return {
            "answer": answer,
            "model_provider": provider_name,
            "complexity": decision.complexity.value,
            "routing_reason": decision.reason
        }
