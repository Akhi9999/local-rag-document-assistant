import chromadb
from pathlib import Path
import ollama

# Find the project root directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Define database location
CHROMA_DB_PATH = PROJECT_ROOT / "chroma_db"

# Initialise persistent ChromaDB client
client = chromadb.PersistentClient(path=str(CHROMA_DB_PATH))


def get_collection():
    collection = client.get_or_create_collection(
        name="localrag_documents",
        metadata={"description": "LocalRAG document embeddings"},
    )

    return collection


def generate_embeddings(texts: list[str]) -> list[list[float]]:
    """Generate embeddings for a list of text chunks."""

    if not texts:
        return []

    response = ollama.embed(model="nomic-embed-text", input=texts)

    return response["embeddings"]


def store_chunks(chunks: list[dict], filename: str, document_id: str) -> int:
    """Generate embeddings and store document chunks in ChromaDB."""

    if not chunks:
        return 0

    # Extract text from chunks
    texts = [chunk["text"] for chunk in chunks]

    # Generate embeddings
    embeddings = generate_embeddings(texts)

    # Create unique IDs
    ids = [
        f"{document_id}_page_{chunk['page_number']}_chunk_{chunk['chunk_index']}"
        for chunk in chunks
    ]

    # Create metadata
    metadatas = [
        {
            "document_id": document_id,
            "filename": filename,
            "page_number": chunk["page_number"],
            "chunk_index": chunk["chunk_index"],
        }
        for chunk in chunks
    ]

    # Store in ChromaDB
    collection = get_collection()

    collection.upsert(
        ids=ids, documents=texts, embeddings=embeddings, metadatas=metadatas
    )

    return len(chunks)


def search_chunks(
    question: str, n_results: int = 3, document_id: str | None = None
) -> list[dict]:
    """Search ChromaDB for relevant document chunks."""

    if not question.strip():
        raise ValueError("Question cannot be empty")

    if n_results <= 0:
        raise ValueError("n_results must be greater than zero")

    # Generate embedding for the question
    query_embedding = generate_embeddings([question])[0]

    # Retrieve relevant chunks
    collection = get_collection()

    query_params = {"query_embeddings": [query_embedding], "n_results": n_results}

    if document_id:
        query_params["where"] = {"document_id": document_id}

    results = collection.query(**query_params)
    # Format search results
    retrieved_chunks = []

    for i in range(len(results["documents"][0])):
        retrieved_chunks.append(
            {
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i],
                "distance": results["distances"][0][i],
            }
        )

    return retrieved_chunks
