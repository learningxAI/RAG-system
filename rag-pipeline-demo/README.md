# RAG Pipeline Demo

A clean, from-scratch Retrieval-Augmented Generation (RAG) pipeline built with:

- **Pinecone** — managed, cloud-hosted vector database (serverless index)
- **Ollama** — local, open-source models for both embeddings and generation (no OpenAI/Anthropic API key required)
- **Plain Python** — no LangChain/LlamaIndex, so the mechanics of RAG are fully visible and explainable

This is intentionally a **hybrid architecture**: embeddings + generation run locally via Ollama (private, free, fast to iterate on), while the vector index lives in Pinecone (durable, scalable, production-shaped). That split is a good interview talking point — it shows you understand the tradeoffs between local and managed infrastructure.

## Architecture

```
                     ┌─────────────────────┐
                     │   Documents (.txt)   │
                     └──────────┬───────────┘
                                │
                         1. Chunking
                    (src/ingest.py — sliding
                     window, word-based)
                                │
                                ▼
                     ┌─────────────────────┐
                     │  Ollama Embeddings   │
                     │  (nomic-embed-text)  │
                     └──────────┬───────────┘
                                │  vectors
                                ▼
                     ┌─────────────────────┐
                     │   Pinecone Index     │
                     │   (serverless)       │
                     └──────────┬───────────┘
                                │
                     2. Query time
                                │
              User question ──►│  embed question (Ollama)
                                │  ──► similarity search (Pinecone, top_k)
                                │  ──► build context-augmented prompt
                                ▼
                     ┌─────────────────────┐
                     │   Ollama LLM         │
                     │   (e.g. llama3)      │
                     └──────────┬───────────┘
                                │
                                ▼
                       Answer + cited sources
```

## Project structure

```
rag-pipeline-demo/
├── README.md
├── requirements.txt
├── .env.example
├── data/
│   └── sample_docs/       # sample knowledge base for the demo
├── src/
│   ├── config.py          # env-driven configuration
│   ├── ingest.py          # document loading + chunking
│   ├── embeddings.py      # Ollama embedding wrapper
│   ├── vector_store.py    # Pinecone wrapper (create/upsert/query)
│   ├── rag_pipeline.py    # ties it all together: retrieve -> augment -> generate
│   └── cli.py             # command-line interface
├── tests/
│   └── test_ingest.py     # basic unit test for chunking logic
└── demo.py                # end-to-end scripted demo for live walkthroughs
```

## Setup

### 1. Install Ollama and pull the models

```bash
# macOS / Linux
curl -fsSL https://ollama.com/install.sh | sh

ollama pull nomic-embed-text   # embedding model
ollama pull llama3             # generation model
ollama serve                   # runs on http://localhost:11434
```

### 2. Get a free Pinecone API key

Sign up at https://www.pinecone.io — the free tier is enough for this demo.

### 3. Install Python dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 4. Configure environment

```bash
cp .env.example .env
# edit .env and add your PINECONE_API_KEY
```

## Running the demo

**Option A — live HTTP server with web UI (best for interviews):**

```bash
chmod +x run_server.sh
./run_server.sh
```

Then visit:
- **Web UI:** http://localhost:8000
- **Interactive Swagger docs:** http://localhost:8000/docs
- **Raw API calls:** POST to `http://localhost:8000/ingest` and `http://localhost:8000/query`

This is the most impressive demo for an interview — you get a polished UI, live chat, and you can show the Swagger docs to prove you know REST API design.

**Option B — scripted end-to-end demo:**

```bash
python demo.py
```

Ingests the sample docs, builds the Pinecone index, and runs a handful of sample questions against it, printing retrieved chunks + generated answers so you can narrate what's happening at each step.

**Option C — CLI, for interactive exploration:**

```bash
# ingest your own documents
python -m src.cli ingest --path data/sample_docs

# ask a one-off question
python -m src.cli query --question "What is the vacation policy?"

# interactive chat loop
python -m src.cli chat
```

## API Endpoints

The FastAPI server exposes three endpoints:

### `GET /health`
Health check.
```json
{"status": "healthy", "pipeline_ready": true}
```

### `POST /ingest`
Ingest documents and build the index.
```bash
curl -X POST http://localhost:8000/ingest \
  -H "Content-Type: application/json" \
  -d '{"path": "data/sample_docs"}'
```
Response:
```json
{
  "chunks_ingested": 45,
  "status": "Successfully ingested 45 chunks from 'data/sample_docs'"
}
```

### `POST /query`
Query the RAG pipeline. The request is embedded, matched against Pinecone, and a grounded answer is generated.
```bash
curl -X POST http://localhost:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "What is the vacation policy?",
    "top_k": 4
  }'
```
Response:
```json
{
  "question": "What is the vacation policy?",
  "answer": "According to the employee handbook, all full-time employees accrue 20 days of paid vacation per year...",
  "sources": ["company_handbook.txt"],
  "retrieved_chunks": [
    {
      "source": "company_handbook.txt",
      "score": 0.876,
      "text": "All full-time employees accrue 20 days of paid vacation per year..."
    }
  ]
}
```

## How it works, step by step

1. **Chunking** (`src/ingest.py`): documents are split into overlapping word-based windows (default 250 words, 50-word overlap) so context isn't cut off mid-thought at chunk boundaries.
2. **Embedding** (`src/embeddings.py`): each chunk is embedded with Ollama's `nomic-embed-text` model, running entirely on your machine.
3. **Indexing** (`src/vector_store.py`): vectors are upserted into a Pinecone serverless index, with the original chunk text and source filename stored as metadata.
4. **Retrieval** (`src/rag_pipeline.py`): at query time, the question is embedded the same way, and Pinecone's cosine-similarity search returns the top-k most relevant chunks.
5. **Augmentation**: retrieved chunks are formatted into a context block and injected into a prompt template alongside the user's question.
6. **Generation**: the augmented prompt is sent to a local Ollama LLM (`llama3` by default), which answers grounded in the retrieved context, and sources are returned alongside the answer.

## Things worth mentioning in an interview

- **Why chunk with overlap?** Prevents losing meaning at chunk boundaries; tunable via `CHUNK_SIZE`/`CHUNK_OVERLAP` in `.env`.
- **Why Pinecone over an in-memory store?** Durability, horizontal scale, and metadata filtering — demonstrates you've thought about what changes going from a notebook to production.
- **Why Ollama for generation?** No per-token API cost during development/iteration, full data privacy, and it's trivial to swap in OpenAI/Anthropic by changing one function (`src/rag_pipeline.py::_generate`) since the rest of the pipeline is provider-agnostic.
- **Why FastAPI + a web UI?** Shows you can take an ML pipeline and package it as a real service with docs (Swagger/OpenAPI), error handling, and a user-facing interface — not just a notebook or script.
  - Lifespan context manager (`lifespan`) initializes Pinecone/Ollama on startup, not on every request → efficient.
  - Pydantic models for request/response validation → strict, documented API.
  - The HTML UI (inlined) is simple but professional enough for a demo.
- **Extensions you could describe (not yet implemented):** hybrid (BM25 + vector) search, a cross-encoder reranker, streaming responses, RAG evaluation (e.g. RAGAS: faithfulness/answer-relevance scoring), citation-level grounding checks, async ingestion for large documents.

## Extending this project

- Swap `llama3` for any other Ollama model, or point `_generate()` at OpenAI/Anthropic.
- Add a `reranker.py` that re-scores the top-k Pinecone results with a cross-encoder before generation.
- Add `eval.py` with a small labeled Q&A set to measure retrieval precision/recall.
- Wrap `rag_pipeline.py` in a small FastAPI app for a real HTTP endpoint / demo UI.
