
"""Answer research questions using retrieved scientific evidence."""

from src.rag.retriever import Retriever
from src.research.generation_service import generate_answer


def answer_research_question(
    research_model,
    retriever: Retriever,
    question: str,
    top_k: int = 3,
    max_new_tokens: int = 400,
) -> dict:
    """Retrieve relevant evidence and generate a grounded answer."""

    question = question.strip()

    if not question:
        raise ValueError("Question cannot be empty.")

    # Step 1: Retrieve relevant scientific chunks.
    retrieved_chunks = retriever.retrieve(
        question=question,
        top_k=top_k,
    )

    # Step 2: Prepare evidence with source information.
    evidence_sections = []

    for index, chunk in enumerate(retrieved_chunks, start=1):
        evidence_sections.append(
            f"SOURCE {index}\n"
            f"Title: {chunk.get('document_title', 'Unknown')}\n"
            f"Publisher: {chunk.get('source_name', 'Unknown')}\n"
            f"URL: {chunk.get('source_url', 'Unavailable')}\n"
            f"Evidence: {chunk['text']}"
        )

    context = "\n\n".join(evidence_sections)

    # Step 3: Generate an answer using the retrieved evidence.
    generation = generate_answer(
        research_model=research_model,
        question=question,
        max_new_tokens=max_new_tokens,
        context=context,
    )

    # Step 4: Return the answer and its supporting sources.
    sources = []
    seen_urls = set()

    for chunk in retrieved_chunks:
        url = chunk.get("source_url")

        if url and url not in seen_urls:
            sources.append({
                "title": chunk.get("document_title"),
                "source_name": chunk.get("source_name"),
                "url": url,
            })
            seen_urls.add(url)

    return {
        **generation,
        "sources": sources,
        "retrieved_chunks": len(retrieved_chunks),
    }
