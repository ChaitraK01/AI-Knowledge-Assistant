from fastapi import APIRouter
from app.services.embedding_service import generate_embedding, cosine_similarity

router = APIRouter()

@router.post("/embeddings/test")
def test_embedding(text: str):

    embedding = generate_embedding(text)

    return {
        "text": text,
        "embedding_dimensions": len(embedding),
        "embedding_preview": embedding[:10]
    }

@router.post("/embeddings/similarity-test")
def similarity_test():

    sentences = [
        "Employees receive 20 days of annual leave.",
        "Staff members get 20 vacation days every year.",
        "The weather is sunny today."
    ]

    embeddings = [
        generate_embedding(sentence)
        for sentence in sentences
    ]

    return {
        "similarity_1_2": cosine_similarity(
            embeddings[0], embeddings[1]
        ),
        "similarity_1_3": cosine_similarity(
            embeddings[0], embeddings[2]
        ),
        "similarity_2_3": cosine_similarity(
            embeddings[1], embeddings[2]
        )
    }