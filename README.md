# YouTube RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that allows users to chat with YouTube videos using:

- LangChain
- Ollama
- TinyLlama / Phi-3
- FAISS
- Sentence Transformers
- Streamlit

## Features

- Extract YouTube transcripts
- Generate embeddings
- Store vectors in FAISS
- Retrieve relevant chunks
- Answer questions using a local LLM

## Installation

```bash
pip install -r requirements.txt
```

## Run

Create vector database:

```bash
python index.py
```

Start chatbot:

```bash
streamlit run app.py
```

## Architecture

YouTube Video
↓
Transcript
↓
Chunking
↓
Embeddings
↓
FAISS
↓
Retriever
↓
Ollama
↓
Answer
