"""LiteLLM embedding wrapper for provider-agnostic text vectorisation."""

from __future__ import annotations

import litellm
from litellm import Router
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
    avoid payload-size limits.

    When ``GEMINI_API_KEYS`` contains one or more comma-separated keys, a
    LiteLLM :class:`~litellm.Router` is used for all embedding calls.  The
    Router automatically cools down a key that returns a 429 and routes
    subsequent batches to the next available key, providing seamless rotation
    under free-tier rate limits.  If all keys are simultaneously exhausted,
    the ``tenacity`` retry decorator applies exponential backoff (10 s → 20 s →
    40 s → 80 s) before each reattempt.

    When ``GEMINI_API_KEYS`` is empty, calls fall back to direct
    ``litellm.embedding()`` which reads credentials from the environment.

    Attributes:
        _model: The LiteLLM model string passed to the embedding API.
        _router: LiteLLM Router for multi-key load balancing, or ``None`` when
            no keys are configured via ``GEMINI_API_KEYS``.

    Example:
        >>> embedder = LiteLLMEmbedder(config=RagConfig())
        >>> vectors = embedder.embed(["Hello world", "Another sentence"])
    """

    def __init__(self, config: RagConfig) -> None:
        """Initialise the embedder and optionally build a multi-key Router.

        Parses ``GEMINI_API_KEYS`` from config into a list.  When at least one
        key is present, a :class:`~litellm.Router` is constructed with one
        deployment per key.  The Router uses a ``"simple-shuffle"`` strategy
        (random key selection) with a 60-second cooldown on rate-limited keys.

        Args:
            config: Application configuration providing ``EMBEDDING_PROVIDER``
                and ``GEMINI_API_KEYS``.
        """
        self._model: str = config.EMBEDDING_PROVIDER
        keys = [k.strip() for k in config.GEMINI_API_KEYS.split(",") if k.strip()]
        self._router: Router | None = (
            Router(
                model_list=[
                    {
                        "model_name": self._model,
                        "litellm_params": {"model": self._model, "api_key": key},
                    }
                    for key in keys
                ],
                routing_strategy="simple-shuffle",
                cooldown_time=60,
            )
            if keys
            else None
        )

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
            EmbeddingError: If the embedding API call fails for any reason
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
        wait=wait_exponential(multiplier=2, min=10, max=90),
        stop=stop_after_attempt(5),
        reraise=True,
    )
    def _embed_batch(self, batch: list[str]) -> list[list[float]]:
        """Embed a single batch, retrying on transient rate-limit errors.

        Routes through the LiteLLM Router when multiple API keys are configured,
        enabling automatic key rotation on 429 errors.  Falls back to a direct
        ``litellm.embedding()`` call when no keys are configured.

        Args:
            batch: A sub-list of texts to embed (at most ``_BATCH_SIZE`` items).

        Returns:
            List of float vectors corresponding to the batch.
        """
        if self._router is not None:
            response = self._router.embedding(model=self._model, input=batch)
        else:
            response = litellm.embedding(model=self._model, input=batch)
        return [item.embedding for item in response.data]
