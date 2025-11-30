import os
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader, PyPDFLoader, UnstructuredMarkdownLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
import ollama

# ==================== CONFIG ====================
DATA_FOLDER = "book2"          # ← change this to your folder path
CHROMA_PATH = "chroma_db"               # will be created automatically

# Models (change if you want)
LLM_MODEL = "llama3.2:3b"               # fast & good
# LLM_MODEL = "llama3.1:8b"             # better quality
EMBEDDING_MODEL = "mxbai-embed-large:latest"   # best local embeddings 2025

# Ollama server URL (default is localhost:11434, change if Ollama is on another PC)
OLLAMA_BASE_URL = "http://192.168.0.206:11434"  # ← change to your Ollama server's IP, e.g., "http://192.168.1.100:11434"

# ===============================================

def test_ollama_connection():
    """Test connection to Ollama server and check for required models."""
    try:
        client = ollama.Client(host=OLLAMA_BASE_URL)
        models = client.list()
        print("Ollama connection successful.")
        # print(models)
        
        available_models = [m['model'] for m in models.get('models', [])]
        print(f"Available models: {available_models}")
        
        missing_models = []
        if LLM_MODEL not in available_models:
            missing_models.append(LLM_MODEL)
        if EMBEDDING_MODEL not in available_models:
            missing_models.append(EMBEDDING_MODEL)
        
        if missing_models:
            print(f"Warning: Required models not found: {missing_models}")
            print("Please pull them using: ollama pull <model_name>")
            exit(1)
        else:
            print("All required models are available.")
            
    except Exception as e:
        print(f"Failed to connect to Ollama at {OLLAMA_BASE_URL}: {e}")
        exit(1)

# Test Ollama connection before proceeding
test_ollama_connection()

# 1. Load documents from folder (supports .txt, .pdf, .md, .docx, etc.)
print("Loading documents...")
loader = DirectoryLoader(
    DATA_FOLDER,
    glob="**/*",
    loader_cls=TextLoader,           # fallback
    loader_kwargs={"encoding": "utf-8"},
    recursive=True,
    show_progress=True
)
# Override for specific file types
def smart_loader(path):
    if path.endswith(".pdf"):
        return PyPDFLoader(path)
    if path.endswith(".md"):
        return UnstructuredMarkdownLoader(path)
    return TextLoader(path, encoding="utf-8")

docs = DirectoryLoader(DATA_FOLDER, loader_cls=smart_loader, recursive=True).load()

# 2. Split into chunks
print("Splitting into chunks...")
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200,
    length_function=len,
)
chunks = text_splitter.split_documents(docs)
print(f"Created {len(chunks)} chunks")

# 3. Create (or load) vector database with local Ollama embeddings
print("Building vector store...")
embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL)

if os.path.exists(CHROMA_PATH) and len(os.listdir(CHROMA_PATH)) > 0:
    print("Loading existing vector DB...")
    vectorstore = Chroma(persist_directory=CHROMA_PATH, embedding_function=embeddings)
else:
    print("Creating new vector DB (this takes a while first time)...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=CHROMA_PATH
    )

retriever = vectorstore.as_retriever(search_kwargs={"k": 6})

# 4. LLM
llm = ChatOllama(model=LLM_MODEL, temperature=0.7, base_url=OLLAMA_BASE_URL)

# 5. RAG prompt
template = """You are an expert assistant. Answer the question based ONLY on the following context.
If you don't know the answer, say "I don't have information about that in the provided documents."

Context:
{context}

Question: {question}
Answer:"""

prompt = ChatPromptTemplate.from_template(template)

# 6. RAG chain
def format_docs(docs):
    return "\n\n".join(f"Source: {doc.metadata.get('source', 'Unknown')}\nContent: {doc.page_content}" for doc in docs)

chain = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# ==================== CHAT LOOP ====================
print("\nRAG ready! Type 'exit' or 'quit' to stop.\n")
while True:
    query = input("You: ").strip()
    if query.lower() in ["exit", "quit"]:
        break
    if query == "":
        continue

    print("Thinking...")
    response = chain.invoke(query)
    print(f"\nAssistant: {response}\n")
