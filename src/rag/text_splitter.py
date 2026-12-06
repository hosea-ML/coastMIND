
"""Split scientific documents into smaller overlapping text chunks."""


def split_document(
    document: dict,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[dict]:
    """Split a document into chunks while preserving source metadata."""

    text = document.get("text", "").strip()

    if not text:
        raise ValueError("Document text cannot be empty.")

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero.")

    if overlap < 0:
        raise ValueError("overlap cannot be negative.")

    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size.")

    chunks = []
    start = 0
    chunk_number = 1

    while start < len(text):
        end = min(start + chunk_size, len(text))

        # Try to finish at a natural text boundary.
        if end < len(text):
            minimum_boundary = start + int(chunk_size * 0.8)

            for separator in ["\n\n", "\n", ". ", " "]:
                boundary = text.rfind(
                    separator,
                    minimum_boundary,
                    end,
                )

                if boundary != -1:
                    end = boundary + len(separator)
                    break

        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append({
                "chunk_id": chunk_number,
                "document_title": document.get("title"),
                "source_name": document.get("source_name"),
                "source_url": document.get("url"),
                "published_date": document.get("published_date"),
                "text": chunk_text,
                "start_index": start,
                "end_index": end,
            })

            chunk_number += 1

        if end >= len(text):
            break

        # Move backwards slightly to retain context between chunks.
        start = end - overlap

    return chunks
