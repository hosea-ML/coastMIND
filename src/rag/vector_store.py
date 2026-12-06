
"""Store and retrieve scientific document embeddings."""

import json
from pathlib import Path

import numpy as np


class VectorStore:
    """A lightweight persistent vector store."""

    def __init__(self, storage_dir: str = "data/vector_store"):
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)

        self.metadata_path = self.storage_dir / "chunks.json"
        self.vectors_path = self.storage_dir / "embeddings.npy"

    def save(self, chunks: list[dict], embeddings: list[list[float]]):
        """Save document chunks and their corresponding embeddings."""

        if not chunks or len(chunks) != len(embeddings):
            raise ValueError("Each chunk must have one embedding.")

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2 or not np.isfinite(vectors).all():
            raise ValueError("Embeddings must be a valid 2D array.")

        metadata = json.dumps(chunks, indent=2, ensure_ascii=False)

        self.vectors_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.write_text(metadata, encoding="utf-8")
        np.save(self.vectors_path, vectors)

    def load(self) -> tuple[list[dict], np.ndarray]:
        """Load stored chunks and embeddings."""

        if not self.metadata_path.exists() or not self.vectors_path.exists():
            raise FileNotFoundError("No vector store found.")

        chunks = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )
        embeddings = np.load(self.vectors_path)

        if len(chunks) != len(embeddings):
            raise ValueError("Stored chunks and embeddings do not match.")

        return chunks, embeddings
