from src.ingestion.pdf_processor import process_pdf

result = process_pdf("documents/Twintowers_PT_Receipt.pdf")

print(f"Total chunks: {len(result)}")

for chunk in result[:3]:
    print("\n---")
    print(f"Page: {chunk['page_number']}")
    print(f"Chunk: {chunk['chunk_index']}")
    print(chunk["text"][:300])
