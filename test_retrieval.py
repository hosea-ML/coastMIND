
from src.rag.embedding_model import EmbeddingModel
from src.rag.vector_store import VectorStore
from src.rag.retriever import Retriever

embedding_model = EmbeddingModel()
vector_store = VectorStore()

retriever = Retriever(
    embedding_model=embedding_model,
    vector_store=vector_store,
)

question = "What are the environmental effects of shoreline armoring?"

results = retriever.retrieve(question, top_k=3)

print("\nUSER QUESTION:")
print(question)

print("\nRETRIEVED SCIENTIFIC EVIDENCE:")

for rank, result in enumerate(results, start=1):
    print(f"\nRESULT {rank}")
    print("Similarity:", round(result["similarity_score"], 4))
    print("Source:", result["source_name"])
    print("URL:", result["source_url"])
    print("Text:", result["text"][:500])
