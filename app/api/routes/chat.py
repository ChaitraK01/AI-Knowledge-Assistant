from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.core.azure_client import client, deployment_name
from app.services.embedding_service import generate_embedding
from app.services.vector_store import search_similar_chunks

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:

        # 1. Generate embedding for the user's question
        query_embedding = generate_embedding(request.message)

        # 2. Retrieve the most relevant document chunks
        retrieved_chunks = search_similar_chunks(
            query_embedding=query_embedding,
            top_k=3
        )

        # 3. Combine retrieved chunks into context
        context = "\n\n".join(
            chunk["chunk_text"]
            for chunk in retrieved_chunks
        )
        response = client.responses.create(
            model=deployment_name,
            instructions=(
                "You are a document-based question-answering assistant. "
                "Answer questions ONLY using the provided context. "
                "Do not use your own general knowledge or external information. "
                "If the context does not contain the answer, "
                "respond with: 'I could not find the answer in the uploaded documents.' "
                "Do not provide additional explanations or suggestions "
                "when the answer is not available in the context. "
            ),
            input=f"""
                Use the following context to answer the question.
                Context: {context}
                Question: {request.message}
                """
        )

        return ChatResponse(
            answer=response.output_text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens
        )

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to generate an answer: {str(error)}"
        )
