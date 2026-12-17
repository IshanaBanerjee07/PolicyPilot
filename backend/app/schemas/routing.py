from enum import Enum
from pydantic import BaseModel, Field

class QueryComplexity(str, Enum):
    SIMPLE = "simple"
    COMPLEX = "complex"


class ProviderName(str, Enum):
    OLLAMA = "ollama"
    GEMINI = "gemini"


class RoutingDecision(BaseModel):
    complexity: QueryComplexity

    selected_provider: ProviderName

    reason: str = Field(
        min_length=10,
        max_length=300
    )
