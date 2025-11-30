"""
Script to inspect Chroma database contents
"""
import os
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma

# ==================== CONFIG ====================
CHROMA_PATH = "chroma_db"
EMBEDDING_MODEL = "mxbai-embed-large:latest"
OLLAMA_BASE_URL = "http://192.168.0.206:11434"
# ===============================================

print("Loading Chroma database...")
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

if not os.path.exists(CHROMA_PATH):
    print(f"Error: {CHROMA_PATH} does not exist!")
    exit(1)

vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)

# 1. Get collection info
collection = vectorstore._collection
print(f"\n{'='*60}")
print(f"Collection Name: {collection.name}")
print(f"Total Documents: {collection.count()}")
print(f"{'='*60}\n")

# 2. Get all documents (be careful with large collections)
results = collection.get(include=['metadatas', 'documents'])

print(f"Found {len(results['ids'])} documents\n")

# 3. Show first 5 documents
for i in range(min(5, len(results['ids']))):
    print(f"\n--- Document {i+1} ---")
    print(f"ID: {results['ids'][i]}")
    print(f"Source: {results['metadatas'][i].get('source', 'Unknown')}")
    print(f"Content preview (first 200 chars):\n{results['documents'][i][:200]}...")
    print(f"-" * 60)

# 4. Show unique sources
sources = set(meta.get('source', 'Unknown') for meta in results['metadatas'])
print(f"\n\nUnique Sources ({len(sources)}):")
for source in sorted(sources):
    count = sum(1 for meta in results['metadatas'] if meta.get('source') == source)
    print(f"  - {source}: {count} chunks")

# 5. Test a query
print(f"\n\n{'='*60}")
print("Testing a sample query...")
print(f"{'='*60}\n")

test_query = "what is this about"
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
docs = retriever.invoke(test_query)

print(f"Query: '{test_query}'")
print(f"Retrieved {len(docs)} documents:\n")

for i, doc in enumerate(docs):
    print(f"\nResult {i+1}:")
    print(f"Source: {doc.metadata.get('source', 'Unknown')}")
    print(f"Content: {doc.page_content[:300]}...")
    print("-" * 60)
