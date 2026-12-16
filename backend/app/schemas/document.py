from pydantic import BaseModel,Field, ConfigDict
from enum import Enum

class DocumentType(str, Enum):
    REGULATORY_POLICY = "REGULATORY_POLICY"
    COMPLIANCE_GUIDELINE = "COMPLIANCE_GUIDELINE"
    INTERNAL_POLICY = "INTERNAL_POLICY"
    CIRCULAR = "CIRCULAR"

class DocumentCreate(BaseModel):

    model_config = ConfigDict(extra="forbid")
    
    document_name: str=  Field(min_length=3, max_length=200)
    document_type: DocumentType
    description: str | None = None

    