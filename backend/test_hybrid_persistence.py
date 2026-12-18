from app.services.rag.ingestion import IngestionService
from app.services.rag.hybrid_retriever import HybridRetriever

# Create a fresh service.
# BM25 should automatically load its saved corpus.
service = IngestionService()

print(
    "BM25 chunks loaded:",
    len(service.bm25_store.documents)
)

# Inject the persistent BM25 store
retriever = HybridRetriever(
    bm25_store=service.bm25_store
)

# Run hybrid retrieval
results = retriever.search(
    query="financial reporting regulations",
    document_id="doc_2",
    top_k=3,
    candidate_k=5
)

print("\n--- HYBRID RETRIEVAL RESULTS ---")

for result in results:
    print("\nChunk ID:", result["chunk_id"])
    print("Content:", result["text"])
    print("RRF Score:", result.get("rrf_score"))
    print("Reranker Score:", result.get("rerank_score"))