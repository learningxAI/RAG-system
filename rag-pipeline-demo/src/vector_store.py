"""Pinecone-backed vector store: index creation, upsert, and similarity query."""
from pinecone import Pinecone, ServerlessSpec

from src.config import config
from src.ingest import Chunk


class PineconeVectorStore:
    def __init__(self):
        if not config.pinecone_api_key:
            raise RuntimeError(
                "PINECONE_API_KEY is not set. Copy .env.example to .env and add your key."
            )
        self.pc = Pinecone(api_key=config.pinecone_api_key)
        self.index_name = config.pinecone_index_name
        self._ensure_index_exists()
        self.index = self.pc.Index(self.index_name)

    def _ensure_index_exists(self):
        existing = [idx["name"] for idx in self.pc.list_indexes()]
        if self.index_name not in existing:
            self.pc.create_index(
                name=self.index_name,
                dimension=config.embedding_dimension,
                metric="cosine",
                spec=ServerlessSpec(cloud=config.pinecone_cloud, region=config.pinecone_region),
            )

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]):
        vectors = [
            {
                "id": chunk.id,
                "values": embedding,
                "metadata": {
                    "text": chunk.text,
                    "source": chunk.source,
                    "chunk_index": chunk.chunk_index,
                },
            }
            for chunk, embedding in zip(chunks, embeddings)
        ]
        # Batch upserts to stay well under Pinecone's request size limits.
        batch_size = 100
        for i in range(0, len(vectors), batch_size):
            self.index.upsert(vectors=vectors[i : i + batch_size])

    def query(self, query_embedding: list[float], top_k: int = config.top_k) -> list[dict]:
        results = self.index.query(
            vector=query_embedding,
            top_k=top_k,
            include_metadata=True,
        )
        return [
            {
                "id": match["id"],
                "score": match["score"],
                "text": match["metadata"]["text"],
                "source": match["metadata"]["source"],
            }
            for match in results["matches"]
        ]
