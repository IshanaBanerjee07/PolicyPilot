from langchain_google_genai import ChatGoogleGenerativeAI

from app.services.llm.base import BaseLLMProvider
from app.core.config import settings

class GeminiProvider(BaseLLMProvider):

    def __init__(self):
        self.llm = ChatGoogleGenerativeAI(
            model=settings.GEMINI_MODEL,
            google_api_key=settings.GEMINI_API_KEY,
            temperature=0
        )

    def generate(self, prompt: str) -> str:
        response = self.llm.invoke(prompt)

        if isinstance(response.content, str):
            return response.content

        text_parts = [
            block["text"]
            for block in response.content
            if isinstance(block, dict) and block.get("type") == "text"
        ]

        return "\n".join(text_parts)