import math
from app.core.azure_client import (
    client,
    embedding_deployment_name
)

def generate_embedding(text: str) -> list[float]:

    response = client.embeddings.create(
        model=embedding_deployment_name,
        input=text
    )

    return response.data[0].embedding

def generate_chunk_embeddings(chunks: list[str]) -> list[list[float]]:

    if not chunks:
        return []

    response = client.embeddings.create(
        model=embedding_deployment_name,
        input=chunks
    )

    return [
        item.embedding
        for item in sorted(response.data, key=lambda item: item.index)
    ]

def cosine_similarity(
    vector_a: list[float],
    vector_b: list[float]
) -> float:

    dot_product = sum(
        a * b for a, b in zip(vector_a, vector_b)
    )

    magnitude_a = math.sqrt(sum(a * a for a in vector_a))
    magnitude_b = math.sqrt(sum(b * b for b in vector_b))

    if magnitude_a == 0 or magnitude_b == 0:
        raise ValueError("Cannot compare zero vectors.")

    return dot_product / (magnitude_a * magnitude_b)