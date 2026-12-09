from fastapi import APIRouter
from app.services.embedding_service import generate_embedding

router = APIRouter()

@router.post("/embeddings/test")
def test_embedding(text: str):

    embedding = generate_embedding(text)

    return {
        "text": text,
        "embedding_dimensions": len(embedding),
        "embedding_preview": embedding[:10]
    }