from fastapi import APIRouter, UploadFile, File, HTTPException

from app.schemas.document import DocumentResponse
from app.services.document_service import extract_document_text
from app.services.embedding_service import generate_chunk_embeddings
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

        extracted_text, total_pages = extract_document_text(
            file_content,
            file_extension
        )

        # convert extracted text into meaningful chunks
        chunks = chunk_text(extracted_text)

        # convert chunks into embeddings
        embeddings = generate_chunk_embeddings(chunks)

        file_type = file_extension

        return DocumentResponse(
            filename=filename,
            file_type=file_type,
            total_pages=total_pages,
            extracted_text=extracted_text,
            chunks=chunks,
            chunk_count=len(chunks),
            embeddings=embeddings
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
