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

@app.get("/home")
def health_check():
    return {
        "message": "App is running!"
    }