from sentence_transformers import CrossEncoder

class Reranker:

    def __init__(self):

        self.model = CrossEncoder(
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        )

    def rerank(self, query, documents, top_k=5, min_score=None):

        if not documents:
            return []

        # Create query-document pairs
        pairs = [
            [query, document["text"]]
            for document in documents
        ]

        # Calculate relevance scores
        scores = self.model.predict(pairs)

        reranked_results = []

        for document, score in zip(documents, scores):

            score = float(score)

            # Apply filtering if a threshold is provided
            if min_score is not None and score < min_score:
                continue

            reranked_results.append({
                **document,
                "rerank_score": score
            })

        # Sort by relevance score
        reranked_results.sort(
            key=lambda item: item["rerank_score"],
            reverse=True
        )

        return reranked_results[:top_k]