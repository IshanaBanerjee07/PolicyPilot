from app.services.rag.bm25_store import BM25Store

store = BM25Store()

print("Before:", len(store.documents))

store.add_documents(
    chunks=[
        "Financial regulations require accurate reporting."
    ],
    metadatas=[
        {
            "document_id": "doc_2",
            "section": "Reporting"
        }
    ],
    ids=[
        "doc_2_chunk_2"
    ]
)

print("After:", len(store.documents))

print("\nUpdated chunk:")

for chunk_id, document in zip(store.ids, store.documents):
    if chunk_id == "doc_2_chunk_2":
        print(chunk_id, ":", document)