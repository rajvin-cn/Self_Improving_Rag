"""Embedding generation via EURI API (OpenAI-compatible)."""

from openai import OpenAI
from config import (
    EURI_API_KEY, EURI_BASE_URL,
    EMBEDDING_MODEL, EMBEDDING_DIMENSIONS,
)


class EmbeddingClient:
    """Generates embeddings via EURI API.

    Usage:
        client = EmbeddingClient()
        vecs = client.embed(["sentence 1", "sentence 2"])
    """

    def __init__(self, model: str = "", dimensions: int = 0):
        self.model = model or EMBEDDING_MODEL
        self.dimensions = dimensions or EMBEDDING_DIMENSIONS
        self._client = OpenAI(
            api_key=EURI_API_KEY,
            base_url=EURI_BASE_URL,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        resp = self._client.embeddings.create(
            model=self.model,
            input=texts,
            dimensions=self.dimensions,
        )
        return [item.embedding for item in resp.data]
