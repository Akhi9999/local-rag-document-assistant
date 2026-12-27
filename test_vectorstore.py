from src.vectorstore.chroma_store import get_collection, generate_embeddings
from src.vectorstore.chroma_store import store_chunks
from src.vectorstore.chroma_store import search_chunks

# Test collection
collection = get_collection()

print("Collection name:", collection.name)
print("Existing records:", collection.count())


# Test embedding generation
sample_texts = [
    "Employees are entitled to 25 days of annual leave.",
    "Staff members receive 25 days of yearly holiday.",
]

embeddings = generate_embeddings(sample_texts)

print("\nTotal embeddings:", len(embeddings))
print("Dimensions:", len(embeddings[0]))
print("First 5 values:", embeddings[0][:5])


sample_chunks = [
    {
        "page_number": 1,
        "chunk_index": 0,
        "text": "Employees are entitled to 25 days of annual leave.",
    },
    {
        "page_number": 1,
        "chunk_index": 1,
        "text": "Staff members can request additional unpaid leave.",
    },
]

stored_count = store_chunks(
    chunks=sample_chunks,
    filename="employee_handbook.pdf",
    document_id="employee_handbook_001",
)

print("\nChunks stored:", stored_count)

collection = get_collection()

print("Total records in database:", collection.count())

question = "How many holidays can employees take every year?"

results = search_chunks(question=question, n_results=2)

print("\nSearch question:", question)

for result in results:
    print("\nRetrieved text:", result["text"])
    print("Metadata:", result["metadata"])
    print("Distance:", result["distance"])
