"""LiteLLM embedding wrapper for provider-agnostic text vectorisation."""

from __future__ import annotations

import litellm
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_exponential

from advanced_rag.config import RagConfig

_BATCH_SIZE: int = 100


def _is_rate_limit_error(exc: BaseException) -> bool:
    """Return True for transient API errors worth retrying (rate limits, server errors).

    Args:
        exc: The exception raised by the upstream API.

    Returns:
        True if the error appears to be a transient rate-limit or server-side issue.
    """
    message = str(exc).lower()
    return any(
        tag in message
        for tag in (
            "rate limit",
            "429",
            "too many requests",
            "503",
            "service unavailable",
        )
    )


class EmbeddingError(Exception):
    """Raised when the LiteLLM embedding API call fails."""


class LiteLLMEmbedder:
    """Generates dense embedding vectors via LiteLLM's unified embedding API.

    Supports any provider configured in :class:`~advanced_rag.config.RagConfig`
    (OpenAI, Gemini, Ollama, etc.) through a single interface.  Large input lists
    are split into batches of at most ``_BATCH_SIZE`` texts before being sent to
    avoid payload-size limits.  Transient rate-limit errors are retried with
    exponential backoff via ``tenacity``.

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
        avoiding an unnecessary API round-trip.  Large inputs are split into
        batches of ``_BATCH_SIZE`` (100) before being sent.

        Args:
            texts: Non-empty list of strings to embed.

        Returns:
            A list of float vectors in the same order as the input texts.

        Raises:
            EmbeddingError: If the LiteLLM API call fails for any reason
                after all retry attempts are exhausted.
        """
        if not texts:
            return []
        try:
            results: list[list[float]] = []
            for i in range(0, len(texts), _BATCH_SIZE):
                results.extend(self._embed_batch(texts[i : i + _BATCH_SIZE]))
            return results
        except Exception as exc:
            raise EmbeddingError(
                f"Embedding failed for model '{self._model}': {exc}"
            ) from exc

    @retry(
        retry=retry_if_exception(_is_rate_limit_error),
        wait=wait_exponential(multiplier=1, min=2, max=60),
        stop=stop_after_attempt(3),
        reraise=True,
    )
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Embed a single batch, retrying on transient rate-limit errors.

        Args:
            batch: A sub-list of texts to embed (at most ``_BATCH_SIZE`` items).

        Returns:
            List of float vectors corresponding to the batch.
        """
        response = litellm.embedding(model=self._model, input=batch)
        return [item.embedding for item in response.data]
