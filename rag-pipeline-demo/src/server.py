"""FastAPI server for the RAG pipeline.

Run with:  uvicorn src.server:app --reload --host 0.0.0.0 --port 8000

Then visit http://localhost:8000/docs for an interactive Swagger UI.
"""
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from src.rag_pipeline import RAGPipeline

# Global pipeline instance
_pipeline: RAGPipeline | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize the pipeline on startup, clean up on shutdown."""
    global _pipeline
    try:
        _pipeline = RAGPipeline()
        print("✓ RAG Pipeline initialized (Pinecone + Ollama)")
    except Exception as e:
        print(f"✗ Failed to initialize pipeline: {e}")
        raise
    yield
    # Cleanup on shutdown (if needed)


app = FastAPI(
    title="RAG Pipeline Demo API",
    description="Retrieval-Augmented Generation with Pinecone + Ollama",
    version="1.0.0",
    lifespan=lifespan,
)


class IngestRequest(BaseModel):
    path: str


class IngestResponse(BaseModel):
    chunks_ingested: int
    status: str


class QueryRequest(BaseModel):
    question: str
    top_k: int = 4


class RetrievedChunk(BaseModel):
    source: str
    score: float
    text: str


class QueryResponse(BaseModel):
    question: str
    answer: str
    sources: list[str]
    retrieved_chunks: list[RetrievedChunk]


@app.get("/health", tags=["System"])
async def health():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "pipeline_ready": _pipeline is not None,
    }


@app.post("/ingest", response_model=IngestResponse, tags=["Ingestion"])
async def ingest(request: IngestRequest):
    """
    Ingest documents from a directory or file path.
    
    Chunks the documents, embeds them with Ollama, and upserts to Pinecone.
    
    Example:
        POST /ingest
        {"path": "data/sample_docs"}
    """
    if _pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")

    try:
        chunks_ingested = _pipeline.ingest_documents(request.path)
        return IngestResponse(
            chunks_ingested=chunks_ingested,
            status=f"Successfully ingested {chunks_ingested} chunks from '{request.path}'",
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@app.post("/query", response_model=QueryResponse, tags=["Retrieval"])
async def query(request: QueryRequest):
    """
    Query the RAG pipeline.
    
    Retrieves relevant chunks from Pinecone and generates an answer using Ollama.
    
    Example:
        POST /query
        {
            "question": "What is the vacation policy?",
            "top_k": 4
        }
    """
    if _pipeline is None:
        raise HTTPException(status_code=500, detail="Pipeline not initialized")

    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty")

    try:
        result = _pipeline.query(request.question, top_k=request.top_k)
        return QueryResponse(
            question=request.question,
            answer=result["answer"],
            sources=result["sources"],
            retrieved_chunks=[
                RetrievedChunk(
                    source=chunk["source"],
                    score=chunk["score"],
                    text=chunk["text"],
                )
                for chunk in result.get("retrieved_chunks", [])
            ],
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@app.get("/", response_class=HTMLResponse, tags=["UI"])
async def root():
    """Simple HTML UI for the RAG pipeline."""
    return """
    <!DOCTYPE html>
    <html>
    <head>
        <title>RAG Pipeline Demo</title>
        <style>
            * { margin: 0; padding: 0; box-sizing: border-box; }
            body {
                font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                min-height: 100vh;
                display: flex;
                align-items: center;
                justify-content: center;
                padding: 20px;
            }
            .container {
                background: white;
                border-radius: 12px;
                box-shadow: 0 20px 60px rgba(0,0,0,0.3);
                width: 100%;
                max-width: 700px;
                padding: 40px;
            }
            h1 {
                color: #333;
                margin-bottom: 10px;
                font-size: 28px;
            }
            .subtitle {
                color: #666;
                margin-bottom: 30px;
                font-size: 14px;
            }
            .section {
                margin-bottom: 30px;
            }
            .section h2 {
                color: #667eea;
                font-size: 16px;
                margin-bottom: 12px;
                text-transform: uppercase;
                letter-spacing: 1px;
            }
            textarea, input {
                width: 100%;
                padding: 12px;
                border: 1px solid #ddd;
                border-radius: 6px;
                font-family: inherit;
                font-size: 14px;
                margin-bottom: 10px;
                resize: vertical;
            }
            button {
                background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
                color: white;
                border: none;
                padding: 12px 24px;
                border-radius: 6px;
                font-size: 14px;
                cursor: pointer;
                font-weight: 600;
                transition: transform 0.2s, box-shadow 0.2s;
            }
            button:hover {
                transform: translateY(-2px);
                box-shadow: 0 10px 20px rgba(102, 126, 234, 0.3);
            }
            button:active {
                transform: translateY(0);
            }
            #result {
                background: #f9f9f9;
                border: 1px solid #eee;
                border-radius: 6px;
                padding: 20px;
                margin-top: 20px;
                display: none;
            }
            #result.show { display: block; }
            .answer {
                color: #333;
                line-height: 1.6;
                margin-bottom: 15px;
            }
            .sources {
                color: #666;
                font-size: 13px;
            }
            .source-tag {
                display: inline-block;
                background: #e3f2fd;
                color: #1976d2;
                padding: 4px 8px;
                border-radius: 4px;
                margin-right: 6px;
                margin-bottom: 6px;
            }
            .chunk {
                background: white;
                border-left: 3px solid #667eea;
                padding: 10px;
                margin-top: 10px;
                font-size: 12px;
                color: #555;
                line-height: 1.4;
            }
            .chunk-score {
                color: #999;
                font-size: 11px;
            }
            .loading {
                display: none;
                text-align: center;
                color: #667eea;
            }
            .spinner {
                display: inline-block;
                width: 20px;
                height: 20px;
                border: 3px solid #eee;
                border-top-color: #667eea;
                border-radius: 50%;
                animation: spin 0.8s linear infinite;
            }
            @keyframes spin {
                to { transform: rotate(360deg); }
            }
            .error {
                background: #ffebee;
                color: #c62828;
                padding: 12px;
                border-radius: 6px;
                margin-top: 10px;
                font-size: 13px;
            }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🤖 RAG Pipeline Demo</h1>
            <p class="subtitle">Retrieval-Augmented Generation with Pinecone + Ollama</p>

            <div class="section">
                <h2>📚 Ingest Documents</h2>
                <input type="text" id="ingestPath" placeholder="e.g., data/sample_docs" value="data/sample_docs">
                <button onclick="handleIngest()">Ingest</button>
            </div>

            <div class="section">
                <h2>💬 Ask a Question</h2>
                <textarea id="question" placeholder="Ask something about the company or products..." rows="3"></textarea>
                <label>Top K results: <input type="number" id="topK" value="4" min="1" max="10" style="width: 60px;"></label>
                <button onclick="handleQuery()">Query</button>
            </div>

            <div class="loading" id="loading">
                <div class="spinner"></div> Processing...
            </div>

            <div id="result">
                <div style="margin-bottom: 20px;">
                    <strong>Answer:</strong>
                    <div class="answer" id="answer"></div>
                </div>

                <div>
                    <strong>Sources:</strong>
                    <div class="sources" id="sources"></div>
                </div>

                <div style="margin-top: 15px;">
                    <strong>Retrieved Chunks:</strong>
                    <div id="chunks"></div>
                </div>
            </div>
        </div>

        <script>
            async function handleIngest() {
                const path = document.getElementById('ingestPath').value.trim();
                if (!path) {
                    alert('Please enter a path');
                    return;
                }
                showLoading(true);
                try {
                    const resp = await fetch('/ingest', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({path})
                    });
                    const data = await resp.json();
                    if (!resp.ok) throw new Error(data.detail || 'Ingest failed');
                    alert(`✓ ${data.status}`);
                } catch (err) {
                    alert(`✗ Error: ${err.message}`);
                } finally {
                    showLoading(false);
                }
            }

            async function handleQuery() {
                const question = document.getElementById('question').value.trim();
                const topK = parseInt(document.getElementById('topK').value) || 4;
                if (!question) {
                    alert('Please enter a question');
                    return;
                }
                showLoading(true);
                try {
                    const resp = await fetch('/query', {
                        method: 'POST',
                        headers: {'Content-Type': 'application/json'},
                        body: JSON.stringify({question, top_k: topK})
                    });
                    const data = await resp.json();
                    if (!resp.ok) throw new Error(data.detail || 'Query failed');
                    
                    document.getElementById('answer').textContent = data.answer;
                    document.getElementById('sources').innerHTML = data.sources
                        .map(s => `<span class="source-tag">${s}</span>`)
                        .join('');
                    
                    document.getElementById('chunks').innerHTML = data.retrieved_chunks
                        .map((c, i) => `
                            <div class="chunk">
                                <div><strong>${i + 1}. ${c.source}</strong> <span class="chunk-score">score=${c.score.toFixed(3)}</span></div>
                                <div style="margin-top: 6px;">${c.text}</div>
                            </div>
                        `)
                        .join('');
                    
                    document.getElementById('result').classList.add('show');
                } catch (err) {
                    const resultDiv = document.getElementById('result');
                    document.getElementById('answer').innerHTML = `<div class="error">${err.message}</div>`;
                    resultDiv.classList.add('show');
                } finally {
                    showLoading(false);
                }
            }

            function showLoading(show) {
                document.getElementById('loading').style.display = show ? 'block' : 'none';
            }

            // Allow Enter to submit query
            document.getElementById('question').addEventListener('keydown', e => {
                if (e.key === 'Enter' && e.ctrlKey) handleQuery();
            });
        </script>
    </body>
    </html>
    """
