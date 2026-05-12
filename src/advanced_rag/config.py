"""Configuration management for the advanced RAG package."""

import os
from typing import Literal

from pydantic import model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class RagConfigurationError(Exception):
    """Raised when the RAG configuration is invalid or missing required values."""


class RagConfig(BaseSettings):
    """Application configuration loaded from environment variables and an optional .env file.

    Priority order (highest to lowest): init kwargs → environment variables → .env file → defaults.

    Attributes:
        LLM_PROVIDER: LiteLLM provider string for the generative model (e.g. "openai", "gemini", "ollama").
        EMBEDDING_PROVIDER: LiteLLM provider string for the embedding model.
        QDRANT_PATH: Path to the Qdrant storage directory, or ":memory:" for volatile in-process mode.
        QDRANT_COLLECTION: Name of the Qdrant collection used for all vector operations.
        WEB_SEARCH_PROVIDER: Web search backend for the CRAG fallback node ("duckduckgo", "tavily", "none").
        TAVILY_API_KEY: API key for the Tavily search provider; required when WEB_SEARCH_PROVIDER="tavily".
        VECTOR_DIMENSION: Dimensionality of embedding vectors stored in Qdrant (default 1536 for OpenAI).
        L1_RETRIEVAL_LIMIT: Maximum number of candidate chunks returned by the L1 hybrid search pass.
        L3_FINAL_CONTEXT_LIMIT: Maximum number of chunks passed to the generation node after L3 reranking.
        USE_HYDE: Enable HyDE query expansion in custom search mode.
        USE_MQE: Enable Multi-Query Expansion in custom search mode; generates N query variants and merges results via RRF.
        USE_RERANKER: Enable L3 cross-encoder reranking in custom search mode.
        USE_SPARSE: Enable sparse (BM25) retrieval leg in custom search mode.
        USE_CRAG: Enable the CRAG grading loop (relevance grading + web fallback) in custom search mode.
        MAX_RETRIES: Maximum CRAG retry cycles before forcing generation.
        CROSS_ENCODER_MODEL: HuggingFace model identifier for the cross-encoder reranker.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Model routing
    LLM_PROVIDER: str = "openai"
    EMBEDDING_PROVIDER: str = "openai"
    GEMINI_API_KEYS: str = ""  # comma-separated Gemini API keys for load-balanced key rotation

    # Vector database
    QDRANT_PATH: str = ":memory:"
    QDRANT_COLLECTION: str = "rag_default"

    # Web search fallback
    WEB_SEARCH_PROVIDER: Literal["duckduckgo", "tavily", "none"] = "duckduckgo"
    TAVILY_API_KEY: str | None = None

    # Vector store
    VECTOR_DIMENSION: int = 3072
    # VECTOR_DIMENSION: int = 1536

    # Retrieval limits
    L1_RETRIEVAL_LIMIT: int = 100
    L3_FINAL_CONTEXT_LIMIT: int = 5

    # Pipeline toggles (used by "custom" search mode)
    USE_HYDE: bool = False
    USE_MQE: bool = False
    USE_RERANKER: bool = False
    USE_SPARSE: bool = True
    USE_CRAG: bool = True

    # Graph / model constants
    MAX_RETRIES: int = 2
    CROSS_ENCODER_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    @model_validator(mode="after")
    def _require_tavily_key(self) -> "RagConfig":
        """Ensure TAVILY_API_KEY is present whenever the tavily provider is selected."""
        if self.WEB_SEARCH_PROVIDER == "tavily" and self.TAVILY_API_KEY is None:
            raise RagConfigurationError(
                "TAVILY_API_KEY must be set when WEB_SEARCH_PROVIDER is 'tavily'."
            )
        return self

    @model_validator(mode="after")
    def _expose_primary_gemini_key(self) -> "RagConfig":
        """Set GEMINI_API_KEY in the environment from the first entry in GEMINI_API_KEYS.

        All LiteLLM calls (completion and embedding) read GEMINI_API_KEY from the
        environment by default.  When only GEMINI_API_KEYS (plural) is provided,
        this validator ensures the primary key is visible to LiteLLM without
        requiring every call site to pass api_key explicitly.
        """
        if self.GEMINI_API_KEYS and not os.environ.get("GEMINI_API_KEY"):
            keys = [k.strip() for k in self.GEMINI_API_KEYS.split(",") if k.strip()]
            if keys:
                os.environ["GEMINI_API_KEY"] = keys[0]
        return self
