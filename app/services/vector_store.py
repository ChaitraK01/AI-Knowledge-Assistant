import sqlite3
import json
from pathlib import Path
from app.services.embedding_service import cosine_similarity

DB_PATH = (
    Path(__file__).resolve().parents[2]
    / "data"
    / "knowledge_assistant.db"
)

def initialize_vector_store():

    DB_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with sqlite3.connect(DB_PATH) as connection:

        connection.execute("""
            CREATE TABLE IF NOT EXISTS document_chunks (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                document_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                chunk_text TEXT NOT NULL,
                embedding TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                UNIQUE(document_id, chunk_index)
            )
        """)


def save_document_chunks(
    document_id: str,
    filename: str,
    chunks: list[str],
    embeddings: list[list[float]]
):

    if len(chunks) != len(embeddings):
        raise ValueError(
            "Number of chunks and embeddings must match."
        )

    initialize_vector_store()

    records = []

    for index, (chunk, embedding) in enumerate(
        zip(chunks, embeddings)
    ):

        records.append((
            document_id,
            filename,
            index,
            chunk,
            json.dumps(embedding)
        ))

    with sqlite3.connect(DB_PATH) as connection:

        connection.executemany("""
            INSERT INTO document_chunks (
                document_id,
                filename,
                chunk_index,
                chunk_text,
                embedding
            )
            VALUES (?, ?, ?, ?, ?)
        """, records)

    return len(records)

# Get all the document chunks
def get_all_document_chunks():
    initialize_vector_store()

    with sqlite3.connect(DB_PATH) as connection:
        connection.row_factory = sqlite3.Row

        rows = connection.execute("""
            SELECT
                id,
                document_id,
                filename,
                chunk_index,
                chunk_text,
                embedding
            FROM document_chunks
        """).fetchall()

    chunks = []

    for row in rows:
        chunks.append({
            "id": row["id"],
            "document_id": row["document_id"],
            "filename": row["filename"],
            "chunk_index": row["chunk_index"],
            "chunk_text": row["chunk_text"],
            "embedding": json.loads(row["embedding"])
        })

    return chunks

def search_similar_chunks(
    query_embedding: list[float],
    top_k: int = 3,
    similarity_threshold: float = 0.30
):
    chunks = get_all_document_chunks()

    results = []

    for chunk in chunks:
        score = cosine_similarity(
            query_embedding,
            chunk["embedding"]
        )

        results.append({
            "chunk_text": chunk["chunk_text"],
            "filename": chunk["filename"],
            "chunk_index": chunk["chunk_index"],
            "similarity_score": score
        })

    results.sort(
        key=lambda item: item["similarity_score"],
        reverse=True
    )

    filtered_results = [
    item for item in results
    if item["similarity_score"] >= similarity_threshold
]

    return filtered_results[:top_k]