import chromadb
import ollama

# 1. Create a persistent ChromaDB client
client = chromadb.PersistentClient(path="./chroma_db")

# 2. Create a collection
collection = client.get_or_create_collection(name="document_collection")

# 3. Sample documents
documents = [
    "Employees are entitled to 25 days of annual leave.",
    "Staff members receive 25 days of yearly holiday.",
    "The company provides annual salary reviews.",
]

# 4. Generate embeddings
response = ollama.embed(model="nomic-embed-text", input=documents)

embeddings = response["embeddings"]

# 5. Store documents and embeddings
collection.add(ids=["doc1", "doc2", "doc3"], documents=documents, embeddings=embeddings)

print("Documents stored successfully!")
print("Total records:", collection.count())


# 6. Search using a natural language question

question = "How many holidays can employees take every year?"

# Generate embedding for the question
query_response = ollama.embed(model="nomic-embed-text", input=question)

query_embedding = query_response["embeddings"][0]

# Search ChromaDB
results = collection.query(query_embeddings=[query_embedding], n_results=2)

# Display results
print("\nSearch question:", question)

for document, distance in zip(results["documents"][0], results["distances"][0]):
    print("\nRetrieved document:", document)
    print("Distance:", distance)
