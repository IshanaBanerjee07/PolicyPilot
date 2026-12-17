from app.services.rag.hybrid_retriever import HybridRetriever
from app.services.rag.context_builder import ContextBuilder
from app.services.rag.sufficiency_checker import SufficiencyChecker
from app.services.rag.answer_generator import AnswerGenerator

class RAGPipeline:

    def __init__(self, bm25_store):

        self.hybrid_retriever = HybridRetriever(
            bm25_store=bm25_store
        )

        self.context_builder = ContextBuilder()
        self.sufficiency_checker = SufficiencyChecker()
        self.answer_generator = AnswerGenerator()

    def retrieve_and_build_context(
        self,
        query,
        document_id,
        top_k=5
    ):

        # Step 1: Retrieve and rerank relevant chunks
        retrieved_results = self.hybrid_retriever.search(
            query=query,
            document_id=document_id,
            top_k=top_k
        )

        # Step 2: Check evidence sufficiency
        sufficiency_result = self.sufficiency_checker.check(
            retrieved_results
        )

        # Step 3: Abstain if no evidence is available
        if not sufficiency_result["is_sufficient"]:

            return {
                "query": query,
                "status": "INSUFFICIENT",
                "answer": (
                    "I could not find sufficient relevant evidence "
                    "in the uploaded documents to answer this question."
                ),
                "context": "",
                "sources": [],
                "total_sources": 0,
                "reason": sufficiency_result["reason"],
                "model_provider": None,
                "complexity": None
            }

        # Step 4: Build context
        context_result = self.context_builder.build_context(
            retrieved_results
        )

        # Step 5: Generate a grounded answer
        generation_result = self.answer_generator.generate_answer(
            query=query,
            context=context_result["context"]
        )

        # Step 6: Return the final response
        return {
            "query": query,
            "status": "SUFFICIENT",
            "answer": generation_result["answer"],
            "context": context_result["context"],
            "sources": context_result["sources"],
            "total_sources": len(context_result["sources"]),
            "reason": sufficiency_result["reason"],
            "model_provider": generation_result["model_provider"],
            "complexity": generation_result["complexity"],
            "routing_reason": generation_result["routing_reason"]
        }
