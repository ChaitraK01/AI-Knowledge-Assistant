from app.services.embedding_service import generate_embedding
from app.services.vector_store import search_similar_chunks

# 1. Ask a question
question = "What is FastAPI used for?"

# 2. Convert the question into an embedding
query_embedding = generate_embedding(question)

# 3. Find the three most similar document chunks
results = search_similar_chunks(
    query_embedding=query_embedding,
    top_k=3
)

# 4. Display the results
for result in results:
    print("\nFilename:", result["filename"])
    print("Similarity:", result["similarity_score"])
    print("Chunk:", result["chunk_text"][:300])