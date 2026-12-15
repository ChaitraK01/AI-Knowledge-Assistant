from uuid import uuid4
from fastapi import APIRouter, UploadFile, File, HTTPException
from app.schemas.document import DocumentResponse
from app.services.document_service import extract_document_text
from app.services.embedding_service import generate_chunk_embeddings
from app.services.vector_store import save_document_chunks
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

        document_id = str(uuid4())

        stored_chunks = save_document_chunks(
            document_id=document_id,
            filename=filename,
            chunks=chunks,
            embeddings=embeddings
        )

        file_type = file_extension

        return DocumentResponse(
            document_id=document_id,
            filename=filename,
            file_type=file_type,
            total_pages=total_pages,
            extracted_text=extracted_text,
            chunks=chunks,
            chunk_count=len(chunks),
            stored_chunks=stored_chunks,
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
