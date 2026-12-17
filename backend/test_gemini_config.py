from app.core.config import settings

print("Gemini Model:", settings.GEMINI_MODEL)
print("API Key Loaded:", bool(settings.GEMINI_API_KEY))