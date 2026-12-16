from fastapi import APIRouter
from app.schemas.document import DocumentCreate

router = APIRouter()


@router.get("/")
def list_documents():
    return {
        "message": "Document list retrieved successfully",
        "documents": []
    }

@router.post("/")
def upload_document(document: DocumentCreate):
    return {
        "message": "Document received successfully",
        "document": document
    }