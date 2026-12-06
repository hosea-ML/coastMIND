"""Load and extract readable content from scientific webpages."""

from datetime import datetime, timezone
from urllib.parse import urlparse

import requests
from bs4 import BeautifulSoup


def load_web_document(
    url: str,
    source_name: str | None = None,
    timeout: int = 20,
) -> dict:
    """Fetch an HTML webpage and extract its main readable content."""

    parsed_url = urlparse(url)

    if parsed_url.scheme not in {"http", "https"} or not parsed_url.netloc:
        raise ValueError("A valid HTTP or HTTPS URL is required.")

    headers = {"User-Agent": "CoastMindResearchAssistant/1.0"}

    response = requests.get(
        url,
        headers=headers,
        timeout=timeout,
    )
    response.raise_for_status()

    # Correct webpage text encoding where possible.
    response.encoding = response.apparent_encoding

    content_type = response.headers.get("Content-Type", "")

    if "text/html" not in content_type.lower():
        raise ValueError(
            f"Unsupported content type: {content_type}. " "An HTML webpage is required."
        )

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove elements that do not contain useful article content.
    for element in soup(
        [
            "script",
            "style",
            "nav",
            "footer",
            "header",
            "aside",
            "form",
        ]
    ):
        element.decompose()

    title_tag = soup.find("title")
    title = title_tag.get_text(" ", strip=True) if title_tag else ""

    # Prefer the main article content when available.
    main_content = soup.find("article") or soup.find("main") or soup.body

    if main_content is None:
        raise ValueError("No readable webpage content was found.")

    text = main_content.get_text(" ", strip=True)

    # Detect common website error pages.
    error_indicators = [
        "page not found",
        "404 error",
        "access denied",
    ]

    page_check = f"{title} {text[:500]}".lower()

    if any(error in page_check for error in error_indicators):
        raise ValueError(f"The URL returned an error page instead of a document: {url}")

    if len(text) < 100:
        raise ValueError("The webpage returned too little readable text.")

    published_date = None

    date_tag = soup.find(
        "meta",
        attrs={"property": "article:published_time"},
    )

    if date_tag:
        published_date = date_tag.get("content")

    return {
        "title": title or "Untitled document",
        "url": response.url,
        "source_name": source_name or parsed_url.netloc,
        "published_date": published_date,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "text": text,
        "character_count": len(text),
    }
