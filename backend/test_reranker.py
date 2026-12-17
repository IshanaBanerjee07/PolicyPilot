from app.services.rag.reranker import Reranker

def main():

    query = "What are the main types of machine learning?"

    documents = [
        {
            "chunk_id": "chunk_1",
            "text": "Machine learning uses data to make predictions."
        },
        {
            "chunk_id": "chunk_2",
            "text": "Supervised, unsupervised and reinforcement learning are the main types of machine learning."
        },
        {
            "chunk_id": "chunk_3",
            "text": "A database stores and manages structured information."
        }
    ]

    reranker = Reranker()

    results = reranker.rerank(
        query=query,
        documents=documents,
        top_k=3
    )

    print("\n--- RERANKING RESULTS ---")

    for rank, result in enumerate(results, start=1):

        print(f"\nRank: {rank}")
        print("Chunk ID:", result["chunk_id"])
        print("Content:", result["text"])
        print("Rerank Score:", round(result["rerank_score"], 4))


if __name__ == "__main__":
    main()
