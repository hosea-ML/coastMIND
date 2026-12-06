
import pytest

from src.rag.text_splitter import split_document


@pytest.fixture
def sample_document():
    return {
        "title": "Coastal Erosion Research",
        "source_name": "NOAA",
        "url": "https://example.org/coastal-erosion",
        "published_date": None,
        "text": (
            "Coastal erosion is the removal of sediment from shorelines. "
            "Waves and currents contribute to coastal erosion. "
            "Shoreline armoring uses physical structures for protection. "
            "However, these structures can affect natural sediment movement. "
        ) * 20,
    }


def test_split_document_creates_multiple_chunks(sample_document):
    chunks = split_document(
        sample_document,
        chunk_size=200,
        overlap=40,
    )

    assert len(chunks) > 1


def test_split_document_preserves_source_metadata(sample_document):
    chunks = split_document(sample_document, chunk_size=200)

    assert chunks[0]["document_title"] == "Coastal Erosion Research"
    assert chunks[0]["source_name"] == "NOAA"
    assert chunks[0]["source_url"] == sample_document["url"]


def test_split_document_creates_sequential_chunk_ids(sample_document):
    chunks = split_document(sample_document, chunk_size=200)

    ids = [chunk["chunk_id"] for chunk in chunks]

    assert ids == list(range(1, len(chunks) + 1))


def test_split_document_rejects_empty_text():
    with pytest.raises(ValueError):
        split_document({"text": ""})


def test_split_document_rejects_invalid_overlap(sample_document):
    with pytest.raises(ValueError):
        split_document(
            sample_document,
            chunk_size=100,
            overlap=100,
        )


def test_split_document_rejects_invalid_chunk_size(sample_document):
    with pytest.raises(ValueError):
        split_document(
            sample_document,
            chunk_size=0,
        )
