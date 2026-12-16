
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, UploadFile, File, Form, HTTPException
from app.schemas.document import DocumentType

router = APIRouter()

# Project root / storage / documents
PROJECT_ROOT = Path(__file__).resolve().parents[5]
UPLOAD_DIR = PROJECT_ROOT / "storage" / "documents"

MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB


@router.get("/")
def list_documents():
    return {
        "message": "Document list retrieved successfully",
        "documents": []
    }


@router.post("/")
async def upload_document(
    file: UploadFile = File(...),
    document_name: str = Form(..., min_length=3, max_length=200),
    document_type: DocumentType = Form(...),
    description: str | None = Form(None)
):
    # 1. Validate extension
    if Path(file.filename or "").suffix.lower() != ".pdf":
        raise HTTPException(400, "Only PDF files are allowed")

    # 2. Validate MIME type
    if file.content_type != "application/pdf":
        raise HTTPException(400, "Invalid content type")

    # 3. Read and validate PDF signature
    header = await file.read(5)

    if header != b"%PDF-":
        raise HTTPException(400, "Invalid PDF file signature")

    # 4. Generate a safe, unique filename
    file_id = str(uuid4())
    saved_filename = f"{file_id}.pdf"

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    file_path = UPLOAD_DIR / saved_filename

    total_size = 0

    try:
        with file_path.open("wb") as output:
            output.write(header)
            total_size += len(header)

            while True:
                chunk = await file.read(1024 * 1024)

                if not chunk:
                    break

                total_size += len(chunk)

                if total_size > MAX_FILE_SIZE:
                    raise HTTPException(413, "File exceeds 10 MB limit")

                output.write(chunk)

    except Exception:
        file_path.unlink(missing_ok=True)
        raise

    finally:
        await file.close()

    return {
        "message": "Document uploaded successfully",
        "document_id": file_id,
        "document_name": document_name,
        "document_type": document_type,
        "description": description,
        "filename": saved_filename,
        "size_bytes": total_size,
        "status": "UPLOADED"
    }
