
from fastapi import FastAPI

# Create the FastAPI application
app = FastAPI(
    title="PolicyPilot API",
    description="AI-powered Regulatory and Policy Intelligence Platform",
    version="1.0.0"
)

# Root endpoint
@app.get("/")
def home():
    return {
        "message": "Welcome to PolicyPilot!",
        "status": "Backend is running"
    }

# Health check endpoint
@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "PolicyPilot"
    }
