# Schwab FinBot 🤖

A RAG-based AI chatbot that answers questions from 
Schwab financial documents using local LLM.

## Architecture
- **LLM**: Llama3 via Ollama (runs locally, free)
- **Embeddings**: HuggingFace all-MiniLM-L6-v2
- **Vector Store**: ChromaDB
- **Orchestration**: LangChain LCEL
- **UI**: Streamlit

## How It Works
1. PDF loaded and split into 500-token chunks
2. Chunks converted to vector embeddings
3. Stored in ChromaDB vector database
4. User question retrieves top 3 relevant chunks
5. LLM answers using only retrieved context

## Setup
```bash
# Create environment
conda create -n schwab-finbot python=3.11
conda activate schwab-finbot

# Install dependencies
pip install langchain langchain-community langchain-huggingface
pip install langchain-text-splitters langchain-ollama
pip install chromadb pypdf sentence-transformers streamlit

# Install and start Ollama
# Download from ollama.com
ollama pull llama3

# Add your PDF to data/ folder
mkdir data
# Place schwab_annual_report.pdf in data/

# Run the app
streamlit run main.py
```

## Project Structure
