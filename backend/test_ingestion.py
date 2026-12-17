from app.services.rag.ingestion import IngestionService

def main():

    service = IngestionService()

    result = service.process_document(
        file_path= r"C:\Users\KIIT\PolicyPilot\storage\documents\2a30c339-aa6e-4d5d-bbe7-994b3e1ad00c.pdf",
        document_id="test_document_001"
    )

    print("\n--- INGESTION SUMMARY ---")

    print("Document ID:", result["document_id"])
    print("Total Elements:", result["total_elements"])
    print("Total Chunks:", result["total_chunks"])
    print("Total Vectors:", result["total_vectors"])

    # Test BM25 retrieval
    print("\n--- BM25 RETRIEVAL TEST ---")

    bm25_results = service.bm25_store.search(
        query="What is machine learning?",
        top_k=3,
        document_id="test_document_001"
    )

    for i, result in enumerate(bm25_results):
        print(f"\nResult {i + 1}")
        print("Content:", result["text"])
        print("Metadata:", result["metadata"])
        print("BM25 Score:", result["score"])


if __name__ == "__main__":
    main()