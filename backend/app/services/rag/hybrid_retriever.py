import asyncio
from app.services.rag.embeddings import EmbeddingService
from app.services.rag.vector_store import VectorStore
from app.services.rag.reranker import Reranker
from app.core.config import settings

class HybridRetriever:

    def __init__(self, bm25_store):

        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()
        self.bm25_store = bm25_store
        self.reranker = Reranker()

    def reciprocal_rank_fusion(self, result_lists, k=60):

        fused_scores = {}

        for results in result_lists:

            for rank, result in enumerate(results, start=1):

                chunk_id = result["chunk_id"]

                if chunk_id not in fused_scores:
                    fused_scores[chunk_id] = {
                        "score": 0.0,
                        "result": result
                    }

                fused_scores[chunk_id]["score"] += 1 / (k + rank)

        ranked_results = sorted(
            fused_scores.values(),
            key=lambda item: item["score"],
            reverse=True
        )

        return ranked_results

    def convert_semantic_results(self, semantic_results):

        semantic_chunks = []

        for i in range(len(semantic_results["ids"][0])):

            semantic_chunks.append({
                "chunk_id": semantic_results["ids"][0][i],
                "text": semantic_results["documents"][0][i],
                "metadata": semantic_results["metadatas"][0][i]
            })

        return semantic_chunks

    def process_results(self, semantic_chunks, keyword_results,
                        query, top_k):

        # Step 1: Combine results using RRF
        fused_results = self.reciprocal_rank_fusion(
            [semantic_chunks, keyword_results]
        )

        # Step 2: Prepare reranking candidates
        reranking_candidates = []

        for item in fused_results:

            result = item["result"]

            reranking_candidates.append({
                **result,
                "rrf_score": item["score"]
            })

        # Step 3: Rerank using Cross-Encoder
        final_results = self.reranker.rerank(
            query=query,
            documents=reranking_candidates,
            top_k=top_k,
            min_score=settings.RERANKER_MIN_SCORE
        )

        return final_results

    def search(self, query, document_id, top_k=5, candidate_k=10):

        """
        Synchronous retrieval for existing callers.
        """

        query_embedding = self.embedding_service.generate_embedding(query)

        semantic_results = self.vector_store.search(
            query_embedding=query_embedding,
            top_k=candidate_k,
            document_id=document_id
        )

        semantic_chunks = self.convert_semantic_results(
            semantic_results
        )

        keyword_results = self.bm25_store.search(
            query=query,
            top_k=candidate_k,
            document_id=document_id
        )

        return self.process_results(
            semantic_chunks,
            keyword_results,
            query,
            top_k
        )

    async def asearch(self, query, document_id, top_k=5, candidate_k=10):

        """
        Asynchronous retrieval for LangGraph.
        Dense and BM25 searches execute concurrently.
        """

        # Step 1: Generate query embedding
        query_embedding = self.embedding_service.generate_embedding(query)

        # Step 2: Execute both retrieval operations concurrently
        semantic_results, keyword_results = await asyncio.gather(

            asyncio.to_thread(
                self.vector_store.search,
                query_embedding=query_embedding,
                top_k=candidate_k,
                document_id=document_id
            ),

            asyncio.to_thread(
                self.bm25_store.search,
                query=query,
                top_k=candidate_k,
                document_id=document_id
            )
        )

        # Step 3: Convert semantic results
        semantic_chunks = self.convert_semantic_results(
            semantic_results
        )

        # Step 4: Fuse and rerank
        return self.process_results(
            semantic_chunks,
            keyword_results,
            query,
            top_k
        )