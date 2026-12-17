from langchain_ollama import ChatOllama
from app.services.llm.base import BaseLLMProvider

class OllamaProvider(BaseLLMProvider):

    def __init__(self, model_name="llama3.1:8b", temperature=0):
        self.llm = ChatOllama(
            model=model_name,
            temperature=temperature
        )

    def generate(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)
        return response.content
