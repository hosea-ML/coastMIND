
from src.rag.ingestion import ingest_web_document


result = ingest_web_document(
    url="https://oceanservice.noaa.gov/facts/shoreline-armoring.html",
    source_name="NOAA Ocean Service",
)

print("\nDOCUMENT:")
print(result["document"])

print("\nTOTAL CHUNKS:")
print(result["total_chunks"])

for chunk in result["chunks"]:
    print(f"\nCHUNK {chunk['chunk_id']}")
    print(chunk["text"][:300])
    print("SOURCE:", chunk["source_url"])
