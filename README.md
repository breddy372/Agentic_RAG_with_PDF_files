# LangGraph RAG Service

A local AI-powered Retrieval-Augmented Generation (RAG) system built with FastAPI, LangGraph, and FAISS. It provides a conversational memory-enabled API for querying documents.

## Features
- **Hybrid Search**: Combines Dense (FAISS) semantic search with Sparse (BM25) keyword search, merged via Reciprocal Rank Fusion (RRF).
- **Open-Source LLM**: Uses `meta-llama/Llama-3.1-8B-Instruct` via the free HuggingFace Inference API (`novita` provider).
- **Local Embeddings**: Uses `sentence-transformers/all-MiniLM-L6-v2` locally to avoid API costs and rate limits.
- **Conversational Memory**: LangGraph maintains state across conversation turns using `thread_id`.

## Project Structure
- `main.py`: FastAPI server entry point.
- `src/core/agents/graph_builder.py`: LangGraph workflow definition.
- `src/core/agents/langraph_nodes.py`: The individual nodes (input validation, retrieval, bot response).
- `src/services/embedding_service_faiss.py`: FAISS + BM25 hybrid index builder and searcher.
- `src/services/llm_client.py`: HuggingFace LLM client.
- `src/utils/`: Schemas, logging configs, and utilities for parsing documents.

## Setup

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Environment Variables:**
   Create a `.env` file in the root directory and add your HuggingFace API key (with read access):
   ```
   HF_API_KEY="your_huggingface_token_here"
   ```

3. **Prepare Data:**
   Place your documents in the `extracted_data/` directory.

4. **Build the Vector Database:**
   You can manually build the FAISS index by running:
   ```python
   from src.services.embedding_service_faiss import EmbeddingServiceFaiss
   svc = EmbeddingServiceFaiss()
   svc.build_index()
   ```

## Running the API

Start the FastAPI server:
```bash
python main.py
```
*Note: The server runs on `http://localhost:8000` by default. You can view the interactive Swagger docs at `http://localhost:8000/docs`.*

## Example Usage

**cURL Request:**
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{"query": "what info I can get from benefit options pdf", "thread_id": "user-session-123"}'
```
*To maintain conversational memory, keep using the same `thread_id` for related follow-up questions.*
