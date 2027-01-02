# RAG-Based Handbook Q&A Chatbot

An interactive Retrieval-Augmented Generation (RAG) chatbot that allows users to ask questions about PDF documents and receive context-based answers with source references.

## Project Overview

This project uses Large Language Models (LLMs), vector search, and document retrieval to provide accurate answers based on uploaded PDF documents.

## Features

- PDF document ingestion and text extraction
- Text chunking and embedding generation
- Semantic similarity search
- Context-based question answering
- Source references with document and page information
- Interactive Streamlit interface
- Local LLM integration using Ollama
- Vector storage using Qdrant

## Technology Stack

| Component | Technology |
|---|---|
| Frontend | Streamlit |
| LLM | Ollama - Llama 3.2 |
| Embeddings | Nomic Embed Text |
| Vector Database | Qdrant |
| Framework | LangChain |
| Language | Python |
| Containerization | Docker |

## Project Structure

```text
RAG-Chatbot-Project/
├── app.py
├── ingest.py
├── requirements.txt
├── README.md
├── .gitignore
├── lab/
│   └── docker-compose.yml
└── pdfs/
```

## How It Works

1. Load PDF documents.
2. Extract and split document text into chunks.
3. Generate embeddings using Nomic Embed Text.
4. Store document vectors in Qdrant.
5. Retrieve relevant chunks based on user questions.
6. Pass retrieved context to the Llama 3.2 model.
7. Generate answers with document source references.

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/YOUR_USERNAME/RAG-Chatbot-Project.git
cd RAG-Chatbot-Project
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Install and start Ollama

Install Ollama and download the required models:

```bash
ollama pull llama3.2:3b
ollama pull nomic-embed-text
```

### 5. Start Qdrant

Start the Qdrant service using the Docker Compose configuration in the `lab` folder.

```bash
docker compose -f lab/docker-compose.yml up -d qdrant
```

### 6. Add PDF documents

Place your PDF documents inside the `pdfs/` directory.

### 7. Ingest documents

```bash
python ingest.py
```

### 8. Run the application

```bash
streamlit run app.py
```

## Architecture

PDF Documents → Text Extraction → Text Chunking → Embeddings → Qdrant Vector Database → Similarity Search → Ollama LLM → Context-Based Answer

## Note

This project is currently configured for local execution using Ollama and Qdrant. Cloud deployment requires cloud-accessible model and vector database services.

## Author
Yukthesh Motepalli

## Application Preview

![RAG Q&A Chatbot](images/Rag-chatbot-demo.png)
