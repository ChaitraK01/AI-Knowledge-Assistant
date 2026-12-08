import os
from fastapi import FastAPI, HTTPException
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
    answer: str
    input_tokens: int
    output_tokens: int

@app.get("/home")
def health_check():
    return {
        "message": "App is running!"
    }

@app.post("/chat", response_model=ChatResponse)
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