#!/bin/bash
# Start the RAG pipeline HTTP server

set -e

if [ ! -f .env ]; then
    echo "Error: .env file not found. Copy .env.example to .env and add your Pinecone API key."
    exit 1
fi

echo "Starting RAG Pipeline Server..."
echo "  API:  http://localhost:8000"
echo "  Docs: http://localhost:8000/docs"
echo ""

uvicorn src.server:app --reload --host 0.0.0.0 --port 8000
