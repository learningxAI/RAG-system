"""End-to-end RAG pipeline: ingest -> embed -> index -> retrieve -> generate."""
import ollama

from src.config import config
from src.embeddings import OllamaEmbedder
from src.ingest import ingest_path
from src.vector_store import PineconeVectorStore

PROMPT_TEMPLATE = """You are a helpful assistant. Answer the question using ONLY the context below.
If the answer isn't contained in the context, say you don't have enough information.

Context:
{context}

Question: {question}

Answer:"""


class RAGPipeline:
    def __init__(self):
        self.embedder = OllamaEmbedder()
        self.vector_store = PineconeVectorStore()
        self.llm_client = ollama.Client(host=config.ollama_host)

    def ingest_documents(self, path: str) -> int:
        """Chunk, embed, and index all documents found at `path`. Returns chunk count."""
        chunks = ingest_path(path)
        if not chunks:
            return 0
        texts = [c.text for c in chunks]
        embeddings = self.embedder.embed_batch(texts)
        self.vector_store.upsert(chunks, embeddings)
        return len(chunks)

    def retrieve(self, question: str, top_k: int = config.top_k) -> list[dict]:
        query_embedding = self.embedder.embed_text(question)
        return self.vector_store.query(query_embedding, top_k=top_k)

    def _generate(self, question: str, retrieved: list[dict]) -> str:
        context = "\n\n".join(
            f"[Source: {r['source']}]\n{r['text']}" for r in retrieved
        )
        prompt = PROMPT_TEMPLATE.format(context=context, question=question)
        response = self.llm_client.generate(model=config.ollama_llm_model, prompt=prompt)
        return response["response"].strip()

    def query(self, question: str, top_k: int = config.top_k) -> dict:
        """Full RAG query: retrieve relevant chunks, then generate a grounded answer."""
        retrieved = self.retrieve(question, top_k=top_k)
        if not retrieved:
            return {"answer": "No relevant documents found. Have you run ingestion yet?", "sources": []}
        answer = self._generate(question, retrieved)
        sources = sorted({r["source"] for r in retrieved})
        return {"answer": answer, "sources": sources, "retrieved_chunks": retrieved}
