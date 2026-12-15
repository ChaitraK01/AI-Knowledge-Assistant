
from pydantic import BaseModel

class DocumentResponse(BaseModel):
    document_id: str
    filename: str
    file_type: str
    total_pages: int | None
    extracted_text: str
    chunks: list[str]
    chunk_count: int
    stored_chunks: int
    embeddings: list[list[float]]
