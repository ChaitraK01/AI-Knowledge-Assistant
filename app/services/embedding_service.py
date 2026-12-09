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