from src.ingestion.pdf_processor import process_pdf
from src.vectorstore.chroma_store import store_chunks


def ingest_document(pdf_path: str, filename: str, document_id: str) -> dict:
    """Process a PDF and store its chunks in ChromaDB."""

    # 1. Extract and chunk PDF content
    chunks = process_pdf(pdf_path)

    if not chunks:
        raise ValueError("No readable text found in PDF")

    # 2. Generate embeddings and store chunks
    stored_count = store_chunks(
        chunks=chunks, filename=filename, document_id=document_id
    )

    # 3. Return ingestion summary
    return {
        "document_id": document_id,
        "filename": filename,
        "total_chunks": stored_count,
        "status": "success",
    }
