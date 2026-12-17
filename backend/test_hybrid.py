from app.services.rag.ingestion import IngestionService
from app.services.rag.hybrid_retriever import HybridRetriever

def main():

    # Step 1: Create ingestion service
    service = IngestionService()

    # Step 2: Ingest the PDF
    result = service.process_document(
        file_path=r"C:\Users\KIIT\PolicyPilot\storage\documents\2a30c339-aa6e-4d5d-bbe7-994b3e1ad00c.pdf",
        document_id="test_document_001"
    )

    print("\n--- INGESTION SUMMARY ---")
    print("Document ID:", result["document_id"])
    print("Total Chunks:", result["total_chunks"])
    print("Total Vectors:", result["total_vectors"])

    # Step 3: Create hybrid retriever
    # Pass the same BM25 instance used during ingestion
    hybrid_retriever = HybridRetriever(
        bm25_store=service.bm25_store
    )

    # Step 4: Search using both retrieval methods
    query = "What is machine learning and what are its main types?"

    results = hybrid_retriever.search(
        query=query,
        document_id="test_document_001",
        top_k=5
    )

    # Step 5: Display final results
    print("\n--- HYBRID RETRIEVAL RESULTS ---")
    print("Query:", query)

    for rank, result in enumerate(results, start=1):

        print(f"\nResult {rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Section:", result["metadata"]["section_heading"])
        print("Content:", result["text"])
        print("RRF Score:", round(result["rrf_score"], 6))
        print("Rerank Score:", round(result["rerank_score"], 4))

if __name__ == "__main__":
    main()
