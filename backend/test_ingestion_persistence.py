from app.services.rag.ingestion import IngestionService

# Create a fresh ingestion service
service = IngestionService()

# Check whether BM25 loaded existing data
print("BM25 chunks loaded:", len(service.bm25_store.documents))

# Check whether the index was rebuilt
print(
    "BM25 index available:",
    service.bm25_store.bm25_index is not None
)