from app.services.rag.ingestion import IngestionService
from app.services.rag.rag_pipeline import RAGPipeline

def main():

    # Step 1: Initialize ingestion service
    service = IngestionService()

    # Step 2: Ingest PDF
    result = service.process_document(
        file_path=r"C:\Users\KIIT\PolicyPilot\storage\documents\2a30c339-aa6e-4d5d-bbe7-994b3e1ad00c.pdf",
        document_id="test_document_001"
    )

    print("\n--- INGESTION SUMMARY ---")
    print("Document ID:", result["document_id"])
    print("Total Chunks:", result["total_chunks"])
    print("Total Vectors:", result["total_vectors"])

    # Step 3: Initialize RAG pipeline
    # Reuse the same BM25 store populated during ingestion
    rag_pipeline = RAGPipeline(
        bm25_store=service.bm25_store
    )

    query = "Who was the first President of the United States?"

    # Step 4: Debug direct hybrid retrieval
    print("\n--- DEBUG: DIRECT HYBRID RETRIEVAL ---")

    debug_results = rag_pipeline.hybrid_retriever.search(
        query=query,
        document_id="test_document_001",
        top_k=5
    )

    print("Retrieved chunks:", len(debug_results))

    for index, item in enumerate(debug_results, start=1):
        print(f"\nResult {index}")
        print("Chunk ID:", item["chunk_id"])
        print("Reranker Score:", item["rerank_score"])
        print("Section:", item["metadata"].get("section_heading"))
        print("Text:", item["text"][:300])

    # Step 5: Execute complete RAG pipeline
    response = rag_pipeline.retrieve_and_build_context(
        query=query,
        document_id="test_document_001",
        top_k=5
    )

    # Step 6: Display sufficiency status
    print("\n--- SUFFICIENCY STATUS ---")
    print("Status:", response["status"])
    print("Reason:", response["reason"])

    # Step 7: Display retrieved context
    print("\n--- CONTEXT ---")
    print(response["context"])

    # Step 8: Display evidence sources
    print("\n--- SOURCES ---")

    for source in response["sources"]:
        print(source)

    print("\nTotal Sources:", response["total_sources"])

    # Step 9: Display generated answer
    print("\n--- FINAL ANSWER ---")
    print(response["answer"])

    # Step 10: Display model routing information
    print("\n--- MODEL ROUTING ---")
    print("Provider:", response.get("model_provider"))
    print("Complexity:", response.get("complexity"))
    print(
        "Routing Reason:",
        response.get("routing_reason", "Not applicable")
    )


if __name__ == "__main__":
    main()
