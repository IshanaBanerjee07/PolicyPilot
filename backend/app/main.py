from fastapi import FastAPI
from app.core.config import settings
from app.api.v1.routes import health
from app.api.v1.routes import documents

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

app.include_router(
    health.router,
    prefix="/api/v1",
    tags=["Health"]
)

app.include_router(
    documents.router,
    prefix="/api/v1/documents",
    tags=["Documents"]
)