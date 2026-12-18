from app.services.rag.bm25_store import BM25Store

# Create a completely new BM25Store instance
bm25_store = BM25Store()

print("Total chunks loaded:", len(bm25_store.documents))

# Search without ingesting anything again
results = bm25_store.search(
    query="financial reporting regulations",
    document_id="doc_2",
    top_k=3
)

print("\n--- RESULTS AFTER RESTART ---")

for result in results:
    print("Chunk ID:", result["chunk_id"])
    print("Content:", result["text"])
    print("Score:", result["score"])
