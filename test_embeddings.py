
from src.rag.embedding_model import EmbeddingModel

model = EmbeddingModel()

texts = [
    "Coastal erosion is the loss of shoreline sediment.",
    "Waves transport sediment away from the coastline.",
    "Python is a programming language.",
]

embeddings = model.encode(texts)

print("Number of texts:", len(texts))
print("Embedding dimensions:", len(embeddings[0]))
print("First embedding sample:", embeddings[0][:5])

print("\nEmbedding generation successful.")
