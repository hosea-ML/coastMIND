
"""Generate semantic embeddings for scientific text."""

from sentence_transformers import SentenceTransformer


class EmbeddingModel:
    """Convert text into numerical semantic representations."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    ):
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)

    def encode(self, texts: list[str]) -> list[list[float]]:
        """Convert a list of texts into embedding vectors."""

        if not texts:
            raise ValueError("Texts cannot be empty.")

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return embeddings.tolist()
