from app.services.rag.reranker import Reranker

def main():

    reranker = Reranker()

    test_cases = [
        {
            "query": "What are the main types of machine learning?",
            "text": "Supervised, unsupervised and reinforcement learning are the main types of machine learning.",
            "relevant": 1
        },
        {
            "query": "What are the main types of machine learning?",
            "text": "Supervised learning uses labelled examples to train a model.",
            "relevant": 1
        },
        {
            "query": "What are the main types of machine learning?",
            "text": "A database stores and manages structured information.",
            "relevant": 0
        },
        {
            "query": "How does supervised learning work?",
            "text": "Supervised learning trains a model using labelled examples with known target answers.",
            "relevant": 1
        },
        {
            "query": "How does supervised learning work?",
            "text": "Reinforcement learning trains an agent using rewards and penalties.",
            "relevant": 0
        },
        {
            "query": "How does supervised learning work?",
            "text": "A typical software application uses a database to store information.",
            "relevant": 0
        }
    ]

    pairs = [
        [item["query"], item["text"]]
        for item in test_cases
    ]

    scores = reranker.model.predict(pairs)

    thresholds = [-10, -7, -5, -3, 0, 2, 5]

    print("\n--- RELEVANCE THRESHOLD EVALUATION ---")

    for threshold in thresholds:

        true_positive = 0
        false_positive = 0
        false_negative = 0

        for item, score in zip(test_cases, scores):

            predicted = float(score) >= threshold
            actual = item["relevant"] == 1

            if predicted and actual:
                true_positive += 1
            elif predicted and not actual:
                false_positive += 1
            elif not predicted and actual:
                false_negative += 1

        precision = (
            true_positive / (true_positive + false_positive)
            if true_positive + false_positive else 0
        )

        recall = (
            true_positive / (true_positive + false_negative)
            if true_positive + false_negative else 0
        )

        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0
        )

        print(f"\nThreshold: {threshold}")
        print("Precision:", round(precision, 3))
        print("Recall:", round(recall, 3))
        print("F1 Score:", round(f1, 3))


if __name__ == "__main__":
    main()
