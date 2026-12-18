from app.services.rag.ingestion import IngestionService
from app.services.rag.rag_graph import RAGGraph

# Step 1: Initialize ingestion service
# This automatically loads the persistent BM25 corpus
service = IngestionService()

# Step 2: Initialize LangGraph
rag_graph = RAGGraph(
    bm25_store=service.bm25_store
)

# Step 3: Execute the graph
result = rag_graph.run(
    query="financial reporting regulations",
    document_id="doc_2"
)

# Step 4: Display results
print("\n--- LANGGRAPH RETRIEVAL TEST ---")

print("Query:", result["query"])
print("Document ID:", result["document_id"])

print(
    "Retrieved chunks:",
    len(result["retrieved_results"])
)

for item in result["retrieved_results"]:

    print("\nChunk ID:", item["chunk_id"])
    print("Content:", item["text"])
    print("Reranker Score:", item["rerank_score"])