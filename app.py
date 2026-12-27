from fastapi import FastAPI, HTTPException, UploadFile, File
from pydantic import BaseModel
from ollama import chat
from pathlib import Path
import shutil
import uuid
from src.services.rag_service import ask_question

import os
import tempfile
from src.ingestion.pdf_processor import process_pdf
import uuid
from src.services.document_service import ingest_document

app = FastAPI(
    title="LocalRAG - Document Assistant",
    description="A local AI-powered document question-answering application",
    version="0.1.0",
)


# Request Model
class ChatRequest(BaseModel):
    question: str


class RAGQuestionRequest(BaseModel):
    question: str
    document_id: str | None = None


@app.get("/")
def home():
    return {"message": "Welcome to LocalRAG!", "status": "running"}


@app.get("/health")
def health_check():
    return {"status": "healthy", "application": "LocalRAG", "model": "llama3.2:1b"}


@app.get("/about")
def about():
    return {
        "project": "LocalRAG",
        "purpose": "AI-powered document assistant",
        "technology": "Python and FastAPI",
    }


# AI Powered Chat Endpoint
@app.post("/chat")
def chat_with_ai(request: ChatRequest):
    try:
        response = chat(
            model="llama3.2:1b",
            messages=[{"role": "user", "content": request.question}],
        )

        return {"question": request.question, "answer": response.message.content}

    except Exception as e:
        raise HTTPException(
            status_code=500, detail=f"Error communicating with Ollama: {str(e)}"
        )


@app.post("/chat/ask")
def chat_with_documents(request: RAGQuestionRequest):
    try:
        result = ask_question(
            question=request.question, document_id=request.document_id
        )
        return result

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/documents/upload")
async def upload_document(file: UploadFile = File(...)):

    # 1. Validate file extension
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are allowed.")

    # 2. Generate unique document ID
    document_id = str(uuid.uuid4())

    # 3. Create temporary PDF file
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as temp_file:
        temp_file_path = temp_file.name

        content = await file.read()
        temp_file.write(content)

    try:
        # 4. Process PDF and store embeddings
        result = ingest_document(
            pdf_path=temp_file_path, filename=file.filename, document_id=document_id
        )

        # 5. Return ingestion result
        return result

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    finally:
        # 6. Clean up temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

        await file.close()
