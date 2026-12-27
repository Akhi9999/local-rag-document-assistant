# LocalRAG - Document Assistant

Ask questions about your PDF documents using models that run on your own machine.

## Features
- Upload a PDF through an API
- Ask questions across all documents or just one
- See the source file and page numbers used for each answer

## Built with
Python, FastAPI, Ollama, ChromaDB and pypdf

## Getting started
Install [Ollama](https://ollama.com), then run:

```
ollama pull llama3.2:1b
ollama pull nomic-embed-text
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app:app --reload
```

Open http://127.0.0.1:8000/docs to try it.

## Main endpoints
- `POST /documents/upload` - add a PDF
- `POST /chat/ask` - ask a question about your documents
- `POST /chat` - chat with the model without documents

## Status
Early version, still in development.
