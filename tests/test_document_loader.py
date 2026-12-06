from unittest.mock import Mock, patch

import pytest

from src.rag.document_loader import load_web_document


@patch("src.rag.document_loader.requests.get")
def test_load_web_document_extracts_content(mock_get):
    mock_response = Mock()
    mock_response.url = "https://example.org/coastal-research"
    mock_response.headers = {"Content-Type": "text/html"}
    mock_response.text = """
    <html>
        <head>
            <title>Coastal Research</title>
        </head>
        <body>
            <nav>Navigation menu</nav>
            <main>
                <h1>Coastal erosion</h1>
                <p>
                    Coastal erosion is the process through which waves,
                    currents and other natural processes remove sediment
                    from coastlines over time.
                </p>
            </main>
            <footer>Website footer</footer>
        </body>
    </html>
    """
    mock_response.raise_for_status.return_value = None
    mock_get.return_value = mock_response

    result = load_web_document(
        "https://example.org/coastal-research",
        source_name="Example Research Source",
    )

    assert result["title"] == "Coastal Research"
    assert result["source_name"] == "Example Research Source"
    assert "Coastal erosion" in result["text"]
    assert "Navigation menu" not in result["text"]
    assert "Website footer" not in result["text"]
    assert result["character_count"] > 100


def test_load_web_document_rejects_invalid_url():
    with pytest.raises(ValueError):
        load_web_document("not-a-valid-url")