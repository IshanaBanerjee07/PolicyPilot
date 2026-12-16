from app.services.rag.embeddings import EmbeddingService
from app.services.rag.vector_store import VectorStore

embedding_service = EmbeddingService()
vector_store = VectorStore()

chunks = [
    "Applicants must be Indian citizens.",
    "Applicants must have an annual income of five lakh rupees.",
    "Identity proof and address proof are mandatory."
]

embeddings = [
    embedding_service.generate_embedding(chunk)
    for chunk in chunks
]

metadata = [
    {"page": 1, "section": "Eligibility"},
    {"page": 2, "section": "Income"},
    {"page": 3, "section": "Documents"}
]

vector_store.add_chunks(
    ids=["chunk_001", "chunk_002", "chunk_003"],
    chunks=chunks,
    embeddings=embeddings,
    metadatas=metadata
)

query = "Who is eligible to apply?"
query_embedding = embedding_service.generate_embedding(query)

results = vector_store.search(query_embedding, top_k=2)

print(results["documents"])
print(results["metadatas"])
print(results["distances"])
