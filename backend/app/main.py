from fastapi import FastAPI
from app.core.config import settings

# Create the FastAPI application
app = FastAPI(
    title=settings.APP_NAME,
    description="AI-powered Regulatory and Policy Intelligence Platform",
    version=settings.APP_VERSION,
    debug=settings.DEBUG
)


@app.get("/")
def home():
    return {
        "message": f"Welcome to {settings.APP_NAME}!",
        "status": "Backend is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": settings.APP_NAME
    }