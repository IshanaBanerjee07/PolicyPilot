from typing import TypedDict, Any

class RAGState(TypedDict, total=False):

    # User input
    query: str
    document_id: str

    # Retrieval
    retrieved_results: list[dict[str, Any]]

    # Evidence sufficiency
    is_sufficient: bool
    sufficiency_reason: str

    # Context construction
    context: str
    sources: list[dict[str, Any]]

    # Answer generation
    answer: str
    model_provider: str
    complexity: str
    routing_reason: str

    # Final response
    status: str