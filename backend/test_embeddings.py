from app.services.rag.embeddings import EmbeddingService
from sklearn.metrics.pairwise import cosine_similarity

service = EmbeddingService()

text1 = "Applicants must be Indian citizens."
text2 = "Only Indian nationals are eligible."
text3 = "Applicants must have an annual income of five lakh rupees."

texts=[text1,text2,text3]

vectors = [
    service.generate_embedding(text)
    for text in texts
]

similarity = cosine_similarity(vectors)

print(similarity)
