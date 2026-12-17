from app.services.rag.reranker import Reranker

def main():

    reranker = Reranker()

    test_cases = [
        {
            "query": "What are the main types of machine learning?",
            "documents": [
                {
                    "chunk_id": "relevant_1",
                    "text": "Supervised, unsupervised and reinforcement learning are the main types of machine learning."
                },
                {
                    "chunk_id": "relevant_2",
                    "text": "Supervised learning uses labelled examples to train a model."
                },
                {
                    "chunk_id": "irrelevant_1",
                    "text": "A database stores and manages structured information."
                }
            ]
        },
        {
            "query": "How does supervised learning work?",
            "documents": [
                {
                    "chunk_id": "relevant_3",
                    "text": "Supervised learning trains a model using labelled examples with known target answers."
                },
                {
                    "chunk_id": "irrelevant_2",
                    "text": "Reinforcement learning trains an agent using rewards and penalties."
                },
                {
                    "chunk_id": "irrelevant_3",
                    "text": "A typical software application uses a database to store information."
                }
            ]
        }
    ]

    for test_case in test_cases:

        query = test_case["query"]

        results = reranker.rerank(
            query=query,
            documents=test_case["documents"],
            top_k=10
        )

        print("\nQuery:", query)
        print("-" * 60)

        for result in results:
            print(
                result["chunk_id"],
                "| Score:",
                round(result["rerank_score"], 4)
            )

if __name__ == "__main__":
    main()
