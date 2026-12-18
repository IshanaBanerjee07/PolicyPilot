import json
import re
import os
from pathlib import Path
from rank_bm25 import BM25Okapi

class BM25Store:

    def __init__(self, storage_path=None):

        project_root = Path(__file__).resolve().parents[4]

        if storage_path is None:
            storage_path = (
                project_root / "storage" / "bm25" / "bm25_corpus.json"
            )

        self.storage_path = Path(storage_path)

        self.bm25_index = None
        self.documents = []
        self.metadatas = []
        self.ids = []

        # Load previously stored documents, if available
        self.load_index()

    def tokenize(self, text: str):
        """
        Convert text into lowercase tokens.
        """
        return re.findall(r"\b\w+\b", text.lower())

    def rebuild_index(self):
        """
        Rebuild BM25 index from stored documents.
        """

        if not self.documents:
            self.bm25_index = None
            return

        tokenized_documents = [
            self.tokenize(document)
            for document in self.documents
        ]

        self.bm25_index = BM25Okapi(tokenized_documents)

    def save_index(self):
        """
        Save the BM25 corpus to persistent JSON storage.
        """

        self.storage_path.parent.mkdir(
            parents=True,
            exist_ok=True
        )

        data = {
            "ids": self.ids,
            "documents": self.documents,
            "metadatas": self.metadatas
        }

        temporary_path = self.storage_path.with_suffix(".tmp")

        with open(temporary_path, "w", encoding="utf-8") as file:
            json.dump(data, file, ensure_ascii=False, indent=2)

        # Replace the previous file atomically
        os.replace(temporary_path, self.storage_path)

    def load_index(self):
        """
        Load stored documents and rebuild BM25.
        """

        if not self.storage_path.exists():
            return

        with open(self.storage_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        self.ids = data["ids"]
        self.documents = data["documents"]
        self.metadatas = data["metadatas"]

        if not (
            len(self.ids) == len(self.documents) == len(self.metadatas)
        ):
            raise ValueError("Stored BM25 data has inconsistent lengths")

        self.rebuild_index()

    def add_documents(self, chunks, metadatas, ids):
        """
        Insert new chunks or update existing chunks by ID.
        """

        if not (len(chunks) == len(metadatas) == len(ids)):
            raise ValueError(
                "Chunks, metadata and IDs must have equal lengths"
            )

        if not chunks:
            raise ValueError("No chunks provided")

        # Preserve existing records, indexed by chunk ID
        records = {
            chunk_id: {
                "text": document,
                "metadata": metadata
            }
            for chunk_id, document, metadata
            in zip(self.ids, self.documents, self.metadatas)
        }

        # Insert or update incoming records
        for chunk_id, chunk, metadata in zip(ids, chunks, metadatas):

            records[chunk_id] = {
                "text": chunk,
                "metadata": metadata
            }

        # Rebuild the internal lists
        self.ids = list(records.keys())

        self.documents = [
            record["text"] for record in records.values()
        ]

        self.metadatas = [
            record["metadata"] for record in records.values()
        ]

        # Rebuild and persist
        self.rebuild_index()
        self.save_index()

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

            if (
                document_id
                and metadata.get("document_id") != document_id
            ):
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