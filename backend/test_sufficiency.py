
from app.services.rag.sufficiency_checker import SufficiencyChecker

def main():

    checker = SufficiencyChecker()

    results_with_evidence = [
        {
            "chunk_id": "chunk_1",
            "text": "Supervised learning uses labelled examples.",
            "rerank_score": 2.5
        }
    ]

    result = checker.check(results_with_evidence)

    print("\n--- TEST 1: EVIDENCE AVAILABLE ---")
    print(result)

    for item in results_with_evidence:
        print({
            "text": item["text"][:150],
            "rerank_score": item.get("rerank_score")
        })

    results_without_evidence = []

    result = checker.check(results_without_evidence)

    print("\n--- TEST 2: NO EVIDENCE ---")
    print(result)


if __name__ == "__main__":
    main()
