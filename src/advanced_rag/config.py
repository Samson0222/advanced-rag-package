"""Configuration management for the advanced RAG package."""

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
        L1_RETRIEVAL_LIMIT: Maximum number of candidate chunks returned by the L1 hybrid search pass.
        L3_FINAL_CONTEXT_LIMIT: Maximum number of chunks passed to the generation node after L3 reranking.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    # Model routing
    LLM_PROVIDER: str = "openai"
    EMBEDDING_PROVIDER: str = "openai"

    # Vector database
    QDRANT_PATH: str = ":memory:"
    QDRANT_COLLECTION: str = "rag_default"

    # Web search fallback
    WEB_SEARCH_PROVIDER: str = "duckduckgo"
    TAVILY_API_KEY: str | None = None

    # Retrieval limits
    L1_RETRIEVAL_LIMIT: int = 100
    L3_FINAL_CONTEXT_LIMIT: int = 5
