from app.services.rag.context_builder import ContextBuilder

def main():

    reranked_results = [
        {
            "chunk_id": "chunk_1",
            "text": "Supervised learning uses labelled examples.",
            "metadata": {
                "document_id": "policy_001",
                "section_heading": "Supervised Learning",
                "page_numbers": "1"
            },
            "rerank_score": 8.5
        },
        {
            "chunk_id": "chunk_2",
            "text": "Unsupervised learning uses data without labels.",
            "metadata": {
                "document_id": "policy_001",
                "section_heading": "Unsupervised Learning",
                "page_numbers": "2"
            },
            "rerank_score": 7.2
        }
    ]

    context_builder = ContextBuilder()

    result = context_builder.build_context(reranked_results)

    print("\n--- GENERATED CONTEXT ---")
    print(result["context"])

    print("\n--- EVIDENCE SOURCES ---")

    for source in result["sources"]:
        print(source)


if __name__ == "__main__":
    main()
