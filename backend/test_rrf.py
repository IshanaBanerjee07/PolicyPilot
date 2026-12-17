from app.services.rag.hybrid_retriever import HybridRetriever

def main():

    semantic_results = [
        {"chunk_id": "A", "text": "Loan eligibility criteria"},
        {"chunk_id": "B", "text": "Applicant income requirements"},
        {"chunk_id": "C", "text": "Loan repayment rules"}
    ]

    keyword_results = [
        {"chunk_id": "B", "text": "Applicant income requirements"},
        {"chunk_id": "A", "text": "Loan eligibility criteria"},
        {"chunk_id": "D", "text": "Required documents"}
    ]

    retriever = HybridRetriever()

    results = retriever.reciprocal_rank_fusion(
        [semantic_results, keyword_results]
    )

    print("\n--- RRF RESULTS ---")

    for item in results:
        print(
            "Chunk:", item["result"]["chunk_id"],
            "| RRF Score:", round(item["score"], 5)
        )

if __name__ == "__main__":
    main()
