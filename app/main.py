from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# Create FastAPI application
app = FastAPI(title="AI Knowledge Assistant")

@app.get("/home")
def health_check():
    return {
        "message": "App is running!"
    }