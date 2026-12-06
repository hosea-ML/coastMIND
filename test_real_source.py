from src.rag.document_loader import load_web_document

url = "https://oceanservice.noaa.gov/facts/shoreline-armoring.html"

document = load_web_document(
    url=url,
    source_name="NOAA Ocean Service",
)

print("\nDOCUMENT TITLE:")
print(document["title"])

print("\nSOURCE:")
print(document["source_name"])

print("\nURL:")
print(document["url"])

print("\nCHARACTER COUNT:")
print(document["character_count"])

print("\nEXTRACTED CONTENT (first 1,500 characters):")
print(document["text"][:1500])