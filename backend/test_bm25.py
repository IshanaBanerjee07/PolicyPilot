from app.services.rag.bm25_store import BM25Store

def main():

    # First document collection
    chunks = [
        "Machine learning uses data to make predictions.",
        "Supervised learning uses labelled training examples.",
        "Reinforcement learning trains an agent using rewards.",
        "Machine learning models require quality training data."
    ]

    metadatas = [
        {"document_id": "doc_1", "section": "Introduction"},
        {"document_id": "doc_1", "section": "Supervised Learning"},
        {"document_id": "doc_2", "section": "Reinforcement Learning"},
        {"document_id": "doc_1", "section": "Training Data"}
    ]

    ids = [
        "doc_1_chunk_1",
        "doc_1_chunk_2",
        "doc_2_chunk_1",
        "doc_1_chunk_3"
    ]

    bm25 = BM25Store()

    bm25.add_documents(
        chunks=chunks,
        metadatas=metadatas,
        ids=ids
    )

    # Add a second batch of documents
    new_chunks = [
        "Financial regulations require accurate reporting.",
        "Compliance officers must review financial statements."
    ]

    new_metadatas = [
        {"document_id": "doc_2", "section": "Reporting"},
        {"document_id": "doc_2", "section": "Compliance"}
    ]

    new_ids = [
        "doc_2_chunk_2",
        "doc_2_chunk_3"
    ]

    bm25.add_documents(
        chunks=new_chunks,
        metadatas=new_metadatas,
        ids=new_ids
    )

    print("\nTotal indexed chunks:", len(bm25.documents))

    # Search Document 2
    results = bm25.search(
        query="financial regulations reporting",
        top_k=3,
        document_id="doc_2"
    )

    print("\n--- DOCUMENT 2 SEARCH ---")

    for result in results:
        print("Chunk ID:", result["chunk_id"])
        print("Content:", result["text"])
        print("Metadata:", result["metadata"])
        print("Score:", result["score"])
        print()

    # Search Document 1
    results = bm25.search(
        query="machine learning training data",
        top_k=3,
        document_id="doc_1"
    )

    print("\n--- DOCUMENT 1 SEARCH ---")

    for result in results:
        print("Chunk ID:", result["chunk_id"])
        print("Content:", result["text"])
        print("Metadata:", result["metadata"])
        print("Score:", result["score"])
        print()

if __name__ == "__main__":
    main()