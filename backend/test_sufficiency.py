from app.services.rag.sufficiency_checker import SufficiencyChecker

def main():

    checker = SufficiencyChecker()

    # Case 1: Evidence exists
    results_with_evidence = [
        {
            "chunk_id": "chunk_1",
            "text": "Supervised learning uses labelled examples."
        }
    ]

    result = checker.check(results_with_evidence)

    print("\n--- TEST 1: EVIDENCE AVAILABLE ---")
    print(result)

    # Case 2: No evidence exists
    results_without_evidence = []

    result = checker.check(results_without_evidence)

    print("\n--- TEST 2: NO EVIDENCE ---")
    print(result)


if __name__ == "__main__":
    main()
