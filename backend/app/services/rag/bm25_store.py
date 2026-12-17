import re
from rank_bm25 import BM25Okapi

class BM25Store:

    def __init__(self):
        self.bm25_index = None
        self.documents = []
        self.metadatas = []
        self.ids = []

    def tokenize(self, text: str):
        """
        Convert text into lowercase tokens.
        """
        return re.findall(r"\b\w+\b", text.lower())

    def add_documents(self, chunks, metadatas, ids):

        if len(chunks) != len(metadatas):
            raise ValueError(
                "Chunks and metadata must have equal lengths"
            )

        if not (len(chunks) == len(metadatas) == len(ids)):
            raise ValueError("Chunks, metadata and IDs must have equal lengths")

        if not chunks:
            raise ValueError("No chunks provided")

        self.documents.extend(chunks)
        self.metadatas.extend(metadatas)
        self.ids.extend(ids)

        tokenized_documents = [
            self.tokenize(chunk)
            for chunk in self.documents
        ]

        self.bm25_index = BM25Okapi(tokenized_documents)

    def search(
        self,
        query: str,
        top_k: int = 3,
        document_id: str = None
    ):
        """
        Retrieve relevant chunks using BM25.
        """

        if self.bm25_index is None:
            raise RuntimeError("BM25 index has not been built")

        if top_k <= 0:
            raise ValueError("top_k must be greater than zero")

        query_tokens = self.tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25_index.get_scores(query_tokens)

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: scores[index],
            reverse=True
        )

        results = []

        for index in ranked_indices:

            metadata = self.metadatas[index]

            score = float(scores[index])
            if score <= 0:
                continue

            if document_id and metadata.get("document_id") != document_id:
                continue

            results.append({
            "chunk_id": self.ids[index],
            "text": self.documents[index],
            "metadata": metadata,
            "score": score
            })

            if len(results) >= top_k:
                break

        return results
