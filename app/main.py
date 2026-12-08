import os
from io import BytesIO
from fastapi import FastAPI, HTTPException, UploadFile, File
from typing import Literal, Optional
from pypdf import PdfReader
from docx import Document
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

# Define answer structure
class StructuredAnswer(BaseModel):
    summary: str
    explanation: str
    key_points: list[str]
    difficulty: Literal["beginner", "intermediate", "advanced"]

# Define API response
class ChatResponse(BaseModel):
    answer: StructuredAnswer
    input_tokens: int
    output_tokens: int

class ExtractedPage(BaseModel):
    page_number: int
    text: str


class DocumentExtractionResponse(BaseModel):
    filename: str
    file_type: str
    page_count: Optional[int]
    character_count: int
    extracted_text: str
    pages: list[ExtractedPage]

def extract_pdf(file_content: bytes):
    pdf = PdfReader(BytesIO(file_content))

    pages = []

    for index, page in enumerate(pdf.pages):
        page_text = page.extract_text() or ""

        pages.append(
            ExtractedPage(
                page_number=index + 1,
                text=page_text
            )
        )

    extracted_text = "\n".join(
        page.text for page in pages
    )

    return extracted_text, len(pdf.pages), pages


def extract_docx(file_content: bytes):
    document = Document(BytesIO(file_content))

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    extracted_text = "\n".join(paragraphs)

    return extracted_text

# Health check
@app.get("/health")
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

@app.post(
    "/documents/upload",
    response_model=DocumentExtractionResponse
)
async def upload_document(file: UploadFile = File(...)):

    filename = file.filename or "uploaded-file"
    file_extension = os.path.splitext(filename)[1].lower()

    # Allow only PDF and DOCX
    if file_extension not in [".pdf", ".docx"]:
        raise HTTPException(
            status_code=400,
            detail="Only PDF and DOCX files are supported."
        )

    # Read uploaded file
    file_content = await file.read()

    # Limit file size to 10 MB
    if len(file_content) > 10 * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail="File size must not exceed 10 MB."
        )

    if not file_content:
        raise HTTPException(
            status_code=400,
            detail="Uploaded file is empty."
        )

    try:
        if file_extension == ".pdf":
            extracted_text, page_count, pages = extract_pdf(
                file_content
            )
            file_type = "pdf"

        else:
            extracted_text = extract_docx(file_content)
            page_count = None
            pages = []
            file_type = "docx"

        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="No readable text found in the document."
            )

        return DocumentExtractionResponse(
            filename=filename,
            file_type=file_type,
            page_count=page_count,
            character_count=len(extracted_text),
            extracted_text=extracted_text,
            pages=pages
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=400,
            detail=f"Unable to read document: {str(error)}"
        )