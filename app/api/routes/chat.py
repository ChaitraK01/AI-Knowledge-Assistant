from fastapi import APIRouter, HTTPException

from app.schemas.chat import ChatRequest, ChatResponse
from app.core.azure_client import client, deployment_name

router = APIRouter()

@router.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):

    try:
        response = client.responses.create(
            model=deployment_name,
            instructions=(
                "You are a helpful AI assistant. "
                "Answer clearly using simple English."
            ),
            input=request.message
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
