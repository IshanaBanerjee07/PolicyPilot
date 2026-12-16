from fastapi import APIRouter

# Create a router
router = APIRouter()

@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "PolicyPilot"
    }