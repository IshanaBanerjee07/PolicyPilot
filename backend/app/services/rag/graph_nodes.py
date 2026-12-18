from app.services.rag.graph_state import RAGState
from app.services.rag.hybrid_retriever import HybridRetriever
from app.services.rag.sufficiency_checker import SufficiencyChecker
from app.services.rag.context_builder import ContextBuilder
from app.services.rag.answer_generator import AnswerGenerator

class RAGNodes:

    def __init__(self, bm25_store):

        self.hybrid_retriever = HybridRetriever(
            bm25_store=bm25_store)

        self.sufficiency_checker = SufficiencyChecker()
        self.context_builder = ContextBuilder()
        self.answer_generator = AnswerGenerator()

    async def retrieve_node(self, state: RAGState):

        # Step 1: Read query and document ID
        query = state["query"]
        document_id = state["document_id"]

        # Step 2: Execute concurrent hybrid retrieval
        retrieved_results = await self.hybrid_retriever.asearch(
            query=query,
            document_id=document_id,
            top_k=5
        )

        # Step 3: Return updated State
        return {
            "retrieved_results": retrieved_results
        }

    def sufficiency_node(self, state: RAGState):

        sufficiency_result = self.sufficiency_checker.check(
            state["retrieved_results"]
        )

        return {
            "is_sufficient": sufficiency_result["is_sufficient"],
            "sufficiency_reason": sufficiency_result["reason"]
        }

    def context_node(self, state: RAGState):

        context_result = self.context_builder.build_context(
            state["retrieved_results"]
        )

        return {
            "context": context_result["context"],
            "sources": context_result["sources"]
        }

    
    def answer_node(self, state: RAGState):

        generation_result = self.answer_generator.generate_answer(
            query=state["query"],
            context=state["context"]
        )

        return {
            "answer": generation_result["answer"],
            "model_provider": generation_result["model_provider"],
            "complexity": generation_result["complexity"],
            "routing_reason": generation_result["routing_reason"],
            "status": "SUFFICIENT"
        }
