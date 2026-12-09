
from fastapi import FastAPI

from app.api.routes import chat, documents, embeddings

app = FastAPI(title="AI Knowledge Assistant")

@app.get("/health")
def health_check():
    return {"status": "healthy"}

app.include_router(chat.router)
app.include_router(documents.router)
app.include_router(embeddings.router)