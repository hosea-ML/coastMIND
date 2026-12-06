
from unittest.mock import patch

from src.rag.ingestion import ingest_web_document


@patch("src.rag.ingestion.split_document")
@patch("src.rag.ingestion.load_web_document")
def test_ingest_web_document(load_mock, split_mock):
    document = {
        "title": "Coastal Erosion",
        "source_name": "NOAA",
        "url": "https://example.org/coastal-erosion",
        "published_date": None,
        "retrieved_at": "2026-12-05T12:00:00+00:00",
        "character_count": 2000,
        "text": "Coastal erosion research content.",
    }

    chunks = [
        {
            "chunk_id": 1,
            "document_title": "Coastal Erosion",
            "source_name": "NOAA",
            "source_url": "https://example.org/coastal-erosion",
            "text": "Coastal erosion research content.",
        }
    ]

    load_mock.return_value = document
    split_mock.return_value = chunks

    result = ingest_web_document(
        url="https://example.org/coastal-erosion",
        source_name="NOAA",
    )

    assert result["document"]["title"] == "Coastal Erosion"
    assert result["document"]["source_name"] == "NOAA"
    assert result["total_chunks"] == 1
    assert result["chunks"] == chunks

    load_mock.assert_called_once()
    split_mock.assert_called_once()
