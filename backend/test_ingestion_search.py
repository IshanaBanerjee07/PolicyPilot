from app.services.rag.embeddings import EmbeddingService
from app.services.rag.vector_store import VectorStore

def main():

    # Initialize services
    embedding_service = EmbeddingService()
    vector_store = VectorStore()

    # User's question
    query = "What is machine learning?"

    # Convert question into an embedding
    query_embedding = embedding_service.generate_embedding(query)

    # Retrieve the most relevant chunks
    results = vector_store.search(
    query_embedding=query_embedding,
    top_k=3,
    document_id="test_document_001"
    )

    print("\n--- SEMANTIC SEARCH RESULTS ---")

    for i, document in enumerate(results["documents"][0]):

        print(f"\nResult {i + 1}")
        print("Content:", document)
        print("Metadata:", results["metadatas"][0][i])
        print("Distance:", results["distances"][0][i])

    # Test document isolation
    empty_results = vector_store.search(
        query_embedding=query_embedding,
        top_k=3,
        document_id="non_existent_document"
    )

    print("\n--- DOCUMENT ISOLATION TEST ---")
    print("Retrieved documents:", empty_results["documents"])

if __name__ == "__main__":
    main()
