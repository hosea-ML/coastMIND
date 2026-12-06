
from src.rag.embedding_model import EmbeddingModel
from src.rag.vector_store import VectorStore
from src.rag.retriever import Retriever
from src.research.model_loader import load_research_model
from src.research.rag_service import answer_research_question

# 1. Load the embedding model and vector store.
embedding_model = EmbeddingModel()
vector_store = VectorStore()

retriever = Retriever(
    embedding_model=embedding_model,
    vector_store=vector_store,
)

# 2. Load the pretrained research model.
research_model = load_research_model()

# 3. Ask a scientific question.
question = "What are the environmental effects of shoreline armoring?"

result = answer_research_question(
    research_model=research_model,
    retriever=retriever,
    question=question,
)

print("\nCOASTMIND ANSWER:")
print(result["answer"])

print("\nRETRIEVED SOURCES:")

for source in result["sources"]:
    print("-", source["source_name"])
    print(" ", source["title"])
    print(" ", source["url"])

print("\nRETRIEVED CHUNKS:", result["retrieved_chunks"])
print("MODEL:", result["model_name"])
print("CONTEXT USED:", result["used_context"])
