from pathlib import Path
import chromadb

class VectorStore:

    def __init__(self, storage_path=None):

        # Find the PolicyPilot project root
        project_root = Path(__file__).resolve().parents[4]

        # Set a permanent ChromaDB storage location
        if storage_path is None:
            storage_path = project_root / "storage" / "chroma"

        self.client = chromadb.PersistentClient(
            path=str(storage_path)
        )

        self.collection = self.client.get_or_create_collection(
            name="policy_documents",
            metadata={"hnsw:space": "cosine"}
        )

    def add_chunks(self, ids, chunks, embeddings, metadatas):

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas
        )

    def search(
    self,
    query_embedding,
    top_k: int = 3,
    document_id: str = None
    ):

        query_arguments = {
            "query_embeddings": [query_embedding],
            "n_results": top_k
        }

        if document_id:
            query_arguments["where"] = {
                "document_id": document_id
            }

        return self.collection.query(**query_arguments)