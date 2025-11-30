# RAG with Ollama and LangChain

A Retrieval-Augmented Generation (RAG) system using local Ollama models and LangChain. This allows you to chat with your documents using AI, with all processing done locally or on a remote Ollama server.

## Features

- 🚀 **Local/Remote Ollama Support** - Run models locally or connect to Ollama on another machine
- 📚 **Multiple Document Formats** - Supports PDF, TXT, Markdown, and more
- 💾 **Vector Database** - Uses ChromaDB (SQLite-based) for efficient document retrieval
- 🔍 **Smart Chunking** - Automatically splits documents into optimal chunks
- 💬 **Interactive Chat** - Chat interface to query your documents
- 🛠️ **Connection Testing** - Validates Ollama connection and model availability before running

## Prerequisites

1. **Ollama** - Install from [ollama.ai](https://ollama.ai)
2. **Python 3.8+**

## Installation

1. Clone or download this repository

2. Create a virtual environment:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Pull required Ollama models:
```bash
ollama pull llama3.2:3b
ollama pull mxbai-embed-large
```

## Configuration

Edit the configuration section in `rag_ollama_langchain.py`:

```python
# ==================== CONFIG ====================
DATA_FOLDER = "book2"          # Folder containing your documents
CHROMA_PATH = "chroma_db"      # Vector database storage path

# Models
LLM_MODEL = "llama3.2:3b"               # Language model for chat
EMBEDDING_MODEL = "mxbai-embed-large:latest"   # Embedding model for vectorization

# Ollama server URL
OLLAMA_BASE_URL = "http://localhost:11434"  # Change to remote IP if needed
# Example remote: "http://192.168.1.100:11434"
```

### Remote Ollama Setup

To use Ollama running on another PC:

1. On the Ollama server machine, start Ollama with:
```bash
OLLAMA_HOST=0.0.0.0:11434 ollama serve
```

2. Update `OLLAMA_BASE_URL` in the config to point to that machine's IP

3. Ensure firewall allows connections on port 11434

## Usage

### Basic Usage

1. Place your documents in the configured folder (default: `book2/`)

2. Run the main script:
```bash
python rag_ollama_langchain.py
```

3. First run will:
   - Test Ollama connection
   - Load and process documents
   - Create vector database (takes time, only done once)

4. Chat with your documents:
```
You: what is chapter 2 about?
Thinking...
Assistant: Based on the provided documents, chapter 2 discusses...
```

### Inspect Database

View what's stored in your vector database:

```bash
# Using the LangChain inspection script
python inspect_chroma.py
```

```
sqlite3 chroma_db/chroma.sqlite3

# Then run SQL queries:
# .tables                          # List all tables
# SELECT * FROM collections;       # Show collections
# SELECT COUNT(*) FROM embeddings; # Count embeddings
# .schema embeddings               # Show table structure
```

## Project Structure

```
rag-langchain/
├── rag_ollama_langchain.py    # Main RAG application
├── inspect_chroma.py           # ChromaDB inspection via LangChain
├── inspect_chroma_sqlite.py   # Direct SQLite database inspection
├── requirements.txt            # Python dependencies
├── book2/                      # Your documents folder
├── chroma_db/                  # Vector database (auto-generated)
│   ├── chroma.sqlite3          # SQLite database
│   └── [uuid]/                 # Vector embeddings
└── README.md                   # This file
```

## Supported Document Formats

- **PDF** - `.pdf` files (via PyPDF)
- **Markdown** - `.md` files
- **Text** - `.txt` files
- **Others** - Additional formats supported by `unstructured` library

## Troubleshooting

### Connection Failed

```
Failed to connect to Ollama at http://192.168.0.206:11434
```

**Solutions:**
- Verify Ollama is running: `curl http://192.168.0.206:11434`
- Check firewall settings
- Ensure correct IP address in config

### Models Not Found

```
Warning: Required models not found: ['llama3.2:3b']
```

**Solution:**
```bash
ollama pull llama3.2:3b
ollama pull mxbai-embed-large
```

### AI Responds "I don't know"

**Possible causes:**
1. **Empty/wrong document folder** - Check `DATA_FOLDER` path
2. **Embedding model mismatch** - If you changed `EMBEDDING_MODEL`, rebuild the database:
   ```bash
   rm -rf chroma_db
   python rag_ollama_langchain.py
   ```
3. **Poor document loading** - Check if PDFs loaded correctly with `inspect_chroma.py`

### Rebuild Vector Database

If you need to recreate the embeddings from scratch:

```bash
# Windows PowerShell
Remove-Item -Recurse -Force chroma_db
python rag_ollama_langchain.py

# Linux/Mac
rm -rf chroma_db
python rag_ollama_langchain.py
```

## Performance Tips

1. **Use faster models for testing:**
   - `llama3.2:1b` - Very fast, less accurate
   - `llama3.2:3b` - Balanced (recommended)
   - `llama3.1:8b` - Better quality, slower

2. **Adjust chunk size** - Smaller chunks = more precise, larger = more context:
```python
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,    # Increase for more context
    chunk_overlap=200,
)
```

3. **Adjust retrieval count** - More documents = more context but slower:
```python
retriever = vectorstore.as_retriever(search_kwargs={"k": 6})  # Default is 6
```

## Alternative Vector Databases

ChromaDB can be replaced with:
- **PostgreSQL + pgvector** - For production use
- **FAISS** - Fast in-memory search
- **Qdrant, Milvus, Weaviate** - Dedicated vector databases

## License

MIT License - Feel free to use and modify

## Contributing

Contributions welcome! Please feel free to submit issues or pull requests.
