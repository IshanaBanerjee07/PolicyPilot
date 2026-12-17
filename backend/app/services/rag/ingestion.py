from app.services.rag.pdf_parser import PDFParser
from app.services.rag.normalized_document import create_normalized_document
from app.services.rag.chunking import chunk_document
from app.services.rag.embeddings import EmbeddingService
from app.services.rag.vector_store import VectorStore
from app.services.rag.bm25_store import BM25Store

class IngestionService:

    def __init__(self):
        self.pdf_parser = PDFParser()
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.bm25_store = BM25Store()

    def process_document(self, file_path: str, document_id: str):

        # Step 1: Parse the PDF
        result = self.pdf_parser.parse_document(file_path)

        # Step 2: Normalize the document
        normalized_document = create_normalized_document(
            result,
            file_path
        )

        # Step 3: Generate structure-aware chunks
        chunks = chunk_document(
            normalized_document,
            chunk_size=1000,
            overlap=100
        )

        # Step 4: Generate embeddings
        chunk_texts = [chunk["text"] for chunk in chunks]

        embeddings = self.embedding_service.generate_embeddings(
            chunk_texts
        )

        # Step 5: Generate unique chunk IDs
        chunk_ids = [
            f"{document_id}_{chunk['chunk_id']}"
            for chunk in chunks
        ]

        # Step 6: Prepare chunk metadata
        metadatas = []

        for chunk in chunks:
            metadatas.append({
                "document_id": document_id,
                "section_heading": chunk["section_heading"],
                "page_numbers": ",".join(
                    str(page) for page in chunk["page_numbers"]
                )
            })

        # Step 7: Store chunks and embeddings
        self.vector_store.add_chunks(
            ids=chunk_ids,
            chunks=chunk_texts,
            embeddings=embeddings,
            metadatas=metadatas
        )

        # Step 8: Build BM25 keyword search index
        self.bm25_store.add_documents(
            chunks=chunk_texts,
            metadatas=metadatas,
            ids=chunk_ids
        )

        return {
            "document_id": document_id,
            "total_elements": normalized_document["total_elements"],
            "total_chunks": len(chunks),
            "total_vectors": len(embeddings)
        }