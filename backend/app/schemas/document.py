from pydantic import BaseModel


class DocumentCreate(BaseModel):
    document_name: str
    document_type: str