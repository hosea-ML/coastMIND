
"""Coordinate scientific document loading and text chunking."""

from src.rag.document_loader import load_web_document
from src.rag.text_splitter import split_document


def ingest_web_document(
    url: str,
    source_name: str | None = None,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> dict:
    """Load a webpage and convert it into metadata-rich text chunks."""

    document = load_web_document(
        url=url,
        source_name=source_name,
    )

    chunks = split_document(
        document=document,
        chunk_size=chunk_size,
        overlap=overlap,
    )

    return {
        "document": {
            "title": document["title"],
            "source_name": document["source_name"],
            "url": document["url"],
            "published_date": document["published_date"],
            "retrieved_at": document["retrieved_at"],
            "character_count": document["character_count"],
        },
        "chunks": chunks,
        "total_chunks": len(chunks),
    }
