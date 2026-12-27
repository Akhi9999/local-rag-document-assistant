from src.services.document_service import ingest_document

result = ingest_document(
    pdf_path="documents/Twintowers_PT_Receipt.pdf",
    filename="Twintowers_PT_Receipt.pdf",
    document_id="sample_document_001",
)

print("Document ingestion result:")
print(result)

from src.vectorstore.chroma_store import get_collection

collection = get_collection()

print("Total records in ChromaDB:", collection.count())
