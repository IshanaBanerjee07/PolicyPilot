from langgraph.graph import StateGraph, START, END
from app.services.rag.graph_state import RAGState
from app.services.rag.graph_nodes import RAGNodes

class RAGGraph:

    def __init__(self, bm25_store):

        self.nodes = RAGNodes(
            bm25_store=bm25_store
        )

        graph_builder = StateGraph(RAGState)

        # Register nodes
        graph_builder.add_node(
            "retrieve",
            self.nodes.retrieve_node
        )

        graph_builder.add_node(
            "check_sufficiency",
            self.nodes.sufficiency_node
        )

        graph_builder.add_node(
            "build_context",
            self.nodes.context_node
        )

        graph_builder.add_node(
            "abstain",
            lambda state: {
                "status": "INSUFFICIENT",
                "answer": (
                    "I could not find sufficient relevant evidence "
                    "in the uploaded documents to answer this question."
                )
            }
        )

        graph_builder.add_node(
            "generate_answer",
            self.nodes.answer_node
        )

        # Connect nodes
        graph_builder.add_edge(START, "retrieve")

        graph_builder.add_edge(
            "retrieve",
            "check_sufficiency"
        )

        graph_builder.add_conditional_edges(
            "check_sufficiency",
            self.route_after_sufficiency,
            {
                "sufficient": "build_context",
                "insufficient": "abstain"
            }
        )

        graph_builder.add_edge(
            "build_context",
            "generate_answer"
        )

        graph_builder.add_edge("generate_answer", END)
        graph_builder.add_edge("abstain", END)

        # Compile graph
        self.graph = graph_builder.compile()

    async def run(self, query: str, document_id: str):

        initial_state = {
            "query": query,
            "document_id": document_id
        }

        return await self.graph.ainvoke(initial_state)

    def route_after_sufficiency(self, state: RAGState):

        if state["is_sufficient"]:
            return "sufficient"

        return "insufficient"