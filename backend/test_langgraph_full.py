import asyncio
from app.services.rag.ingestion import IngestionService
from app.services.rag.rag_graph import RAGGraph

async def main():

    service = IngestionService()

    rag_graph = RAGGraph(
        bm25_store=service.bm25_store
    )

    # Test 1: Sufficient evidence
    print("\n========== TEST 1: SUFFICIENT EVIDENCE ==========")

    result = await rag_graph.run(
        query="What are the financial reporting requirements?",
        document_id="doc_2"
    )

    print("\n--- RETRIEVED EVIDENCE SCORES ---")

    for item in result.get("retrieved_results", []):
        print({
            "chunk_id": item.get("chunk_id"),
            "rerank_score": item.get("rerank_score"),
            "text": item.get("text", "")[:150]
        })

    print("Status:", result.get("status"))
    print("Answer:", result.get("answer"))
    print("Provider:", result.get("model_provider"))
    print("Complexity:", result.get("complexity"))

    print("\nSources:")

    for source in result.get("sources", []):
        print(source)

    # Test 2: Irrelevant question, but document exists
    print("\n========== TEST 2: IRRELEVANT EVIDENCE ==========")

    result = await rag_graph.run(
        query="Who was the first President of the United States?",
        document_id="doc_2"
    )

    print("\n--- RETRIEVED EVIDENCE SCORES ---")

    for item in result.get("retrieved_results", []):
        print({
            "chunk_id": item.get("chunk_id"),
            "rerank_score": item.get("rerank_score"),
            "text": item.get("text", "")[:150]
        })

    print("Status:", result.get("status"))
    print("Sufficiency reason:", result.get("sufficiency_reason"))
    print("Answer:", result.get("answer"))

if __name__ == "__main__":
    asyncio.run(main())
