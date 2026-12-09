
from pydantic import BaseModel

class DocumentResponse(BaseModel):
    filename: str
    file_type: str
    total_pages: int | None
    extracted_text: str
    chunks: list[str]
    chunk_count: int
    embeddings: list[list[float]]
