
from io import BytesIO

from fastapi import APIRouter, UploadFile, File, HTTPException
from pypdf import PdfReader
from docx import Document

from app.schemas.document import DocumentResponse
from app.services.chunking import chunk_text

router = APIRouter()

@router.post("/documents/upload", response_model=DocumentResponse)
async def upload_document(file: UploadFile = File(...)):

    try:
        filename = file.filename or ""
        file_extension = filename.lower().split(".")[-1]

        file_content = await file.read()

        if not file_content:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty."
            )

        if file_extension == "pdf":

            pdf_reader = PdfReader(BytesIO(file_content))

            extracted_text = "\n".join(
                page.extract_text() or ""
                for page in pdf_reader.pages
            )

            total_pages = len(pdf_reader.pages)
            file_type = "pdf"

        elif file_extension == "docx":

            document = Document(BytesIO(file_content))

            extracted_text = "\n".join(
                paragraph.text
                for paragraph in document.paragraphs
            )

            total_pages = None
            file_type = "docx"

        else:
            raise HTTPException(
                status_code=400,
                detail="Only PDF and DOCX files are supported."
            )

        chunks = chunk_text(extracted_text)

        return DocumentResponse(
            filename=filename,
            file_type=file_type,
            total_pages=total_pages,
            extracted_text=extracted_text,
            chunks=chunks,
            chunk_count=len(chunks)
        )

    except HTTPException:
        raise

    except Exception as error:
        raise HTTPException(
            status_code=500,
            detail=f"Unable to process document: {str(error)}"
        )

    finally:
        await file.close()
