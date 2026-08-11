"""Thin wrapper around Ollama's embedding endpoint."""
import ollama

from src.config import config


class OllamaEmbedder:
    def __init__(self, model: str = config.ollama_embed_model, host: str = config.ollama_host):
        self.model = model
        self.client = ollama.Client(host=host)

    def embed_text(self, text: str) -> list[float]:
        response = self.client.embeddings(model=self.model, prompt=text)
        return response["embedding"]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        # Ollama's embeddings endpoint is single-input; loop for clarity.
        # (Swap for a batched call if using a different embedding provider.)
        return [self.embed_text(t) for t in texts]
