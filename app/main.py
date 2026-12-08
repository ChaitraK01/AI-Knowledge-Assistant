import os
from fastapi import FastAPI, HTTPException
from typing import Literal
from pydantic import BaseModel
from dotenv import load_dotenv
from openai import OpenAI
from azure.identity import DefaultAzureCredential, get_bearer_token_provider

# Load environment variables
load_dotenv()

# Azure configuration
endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
deployment_name = os.getenv("AZURE_OPENAI_DEPLOYMENT")

if not endpoint or not deployment_name:
    raise ValueError("Azure configuration is missing!")

# Azure authentication
credential = DefaultAzureCredential()

token_provider = get_bearer_token_provider(credential, "https://ai.azure.com/.default")

# Create OpenAI client
client = OpenAI(
    base_url=endpoint,
    api_key=token_provider
)

# Create FastAPI application
app = FastAPI(title="AI Knowledge Assistant")

# Define incoming request
class ChatRequest(BaseModel):
    message: str

# Define API response
class ChatResponse(BaseModel):
    answer: StructuredAnswer
    input_tokens: int
    output_tokens: int

class StructuredAnswer(BaseModel):
    summary: str
    explanation: str
    key_points: list[str]
    difficulty: Literal["beginner", "intermediate", "advanced"]

# Health check
@app.get("/home")
def health_check():
    return {
        "message": "App is running!"
    }

# Chat endpoint
@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    try:
        response = client.responses.parse(
            model=deployment_name,
            instructions="""You are a helpful AI tutor.
                Answer the user's question using this structure:
                1. Provide a short summary.
                2. Provide a detailed explanation.
                3. Provide important key points.
                4. Classify the difficulty as beginner,
                intermediate, or advanced.

                Use simple English and practical examples.""",
            input=request.message,
            text_format=StructuredAnswer
        )

        return ChatResponse(
            answer=response.output_parsed,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens
        )
    
    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to generate an answer: {str(error)}"
        )