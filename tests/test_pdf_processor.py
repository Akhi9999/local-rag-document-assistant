import pytest

from src.ingestion.pdf_processor import (
    clean_text,
    chunk_text,
    extract_pages,
    process_pdf,
)


def test_clean_text():
    text = "Hello   world\n\n\nThis is a test."

    result = clean_text(text)

    assert result == "Hello world\n\nThis is a test."


def test_chunk_text():
    text = "This is a sample sentence for testing text chunking."

    chunks = chunk_text(text, chunk_size=20, overlap=5)

    assert len(chunks) > 1
    assert all(isinstance(chunk, str) for chunk in chunks)


def test_chunk_text_invalid_parameters():
    with pytest.raises(ValueError):
        chunk_text("Hello world", chunk_size=0)

    with pytest.raises(ValueError):
        chunk_text("Hello world", chunk_size=10, overlap=10)
