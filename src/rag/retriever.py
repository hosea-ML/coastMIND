
"""Retrieve scientific text using semantic similarity."""

import numpy as np

from src.rag.embedding_model import EmbeddingModel
from src.rag.vector_store import VectorStore


class Retriever:
    """Find scientific document chunks relevant to a question."""

    def __init__(
        self,
        embedding_model: EmbeddingModel,
        vector_store: VectorStore,
    ):
        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(self, question: str, top_k: int = 3) -> list[dict]:
        """Return the most relevant stored chunks."""

        question = question.strip()

        if not question:
            raise ValueError("Question cannot be empty.")

        if top_k < 1:
            raise ValueError("top_k must be at least 1.")

        chunks, stored_embeddings = self.vector_store.load()

        query_embedding = np.asarray(
            self.embedding_model.encode([question])[0],
            dtype=np.float32,
        )

        if query_embedding.shape[0] != stored_embeddings.shape[1]:
            raise ValueError("Query and stored embedding dimensions differ.")

        # Both query and stored embeddings are normalized.
        # Their dot product therefore gives cosine similarity.
        similarities = stored_embeddings @ query_embedding

        ranked_indices = np.argsort(similarities)[::-1][:top_k]

        results = []

        for index in ranked_indices:
            result = chunks[int(index)].copy()
            result["similarity_score"] = float(similarities[index])
            results.append(result)

        return results
