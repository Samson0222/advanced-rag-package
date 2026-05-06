"""LiteLLM embedding wrapper for provider-agnostic text vectorisation."""

from __future__ import annotations

import litellm

from advanced_rag.config import RagConfig


class EmbeddingError(Exception):
    """Raised when the LiteLLM embedding API call fails."""


class LiteLLMEmbedder:
    """Generates dense embedding vectors via LiteLLM's unified embedding API.

    Supports any provider configured in :class:`~advanced_rag.config.RagConfig`
    (OpenAI, Gemini, Ollama, etc.) through a single interface.

    Attributes:
        _model: The LiteLLM model string passed to :func:`litellm.embedding`.

    Example:
        >>> embedder = LiteLLMEmbedder(config=RagConfig())
        >>> vectors = embedder.embed(["Hello world", "Another sentence"])
    """

    def __init__(self, config: RagConfig) -> None:
        """Initialise the embedder from configuration.

        Args:
            config: Application configuration providing ``EMBEDDING_PROVIDER``.
        """
        self._model: str = config.EMBEDDING_PROVIDER

    def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed a list of text strings into dense float vectors.

        Returns immediately with an empty list when ``texts`` is empty,
        avoiding an unnecessary API round-trip.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            A list of float vectors in the same order as the input texts.

        Raises:
            EmbeddingError: If the LiteLLM API call fails for any reason.
        """
        if not texts:
            return []
        try:
            response = litellm.embedding(model=self._model, input=texts)
            return [item.embedding for item in response.data]
        except Exception as exc:
            raise EmbeddingError(
                f"Embedding failed for model '{self._model}': {exc}"
            ) from exc
