
from src.rag.ingestion import ingest_web_document
from src.rag.embedding_model import EmbeddingModel
from src.rag.vector_store import VectorStore

# 1. Load and split the NOAA document.
result = ingest_web_document(
    url="https://oceanservice.noaa.gov/facts/shoreline-armoring.html",
    source_name="NOAA Ocean Service",
)

chunks = result["chunks"]

# 2. Generate embeddings for every chunk.
embedding_model = EmbeddingModel()

texts = [chunk["text"] for chunk in chunks]
embeddings = embedding_model.encode(texts)

# 3. Save chunks and embeddings.
store = VectorStore()
store.save(chunks, embeddings)

# 4. Load them back to verify persistence.
saved_chunks, saved_embeddings = store.load()

print("Documents stored:", len(saved_chunks))
print("Embedding matrix shape:", saved_embeddings.shape)
print("First source:", saved_chunks[0]["source_name"])
print("Vector store successfully saved and loaded.")
