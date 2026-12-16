import chromadb

class VectorStore:

    def __init__(self, storage_path: str = "../storage/chroma"):
        self.client = chromadb.PersistentClient(
            path=storage_path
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

    def search(self, query_embedding, top_k: int = 3):
        return self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
