"""Tests for Phase 1 core modules: RagConfig, ChunkMetadata, and AgentState."""

import pytest
from pydantic import ValidationError


class TestRagConfig:
    """Tests for RagConfig settings loading from environment variables."""

    def test_default_values(self, monkeypatch):
        """All fields return correct defaults when no environment variables are set."""
        for key in [
            "LLM_PROVIDER",
            "EMBEDDING_PROVIDER",
            "QDRANT_PATH",
            "QDRANT_COLLECTION",
            "WEB_SEARCH_PROVIDER",
            "TAVILY_API_KEY",
            "VECTOR_DIMENSION",
            "L1_RETRIEVAL_LIMIT",
            "L3_FINAL_CONTEXT_LIMIT",
        ]:
            monkeypatch.delenv(key, raising=False)

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)

        assert config.LLM_PROVIDER == "openai"
        assert config.EMBEDDING_PROVIDER == "openai"
        assert config.QDRANT_PATH == ":memory:"
        assert config.QDRANT_COLLECTION == "rag_default"
        assert config.WEB_SEARCH_PROVIDER == "duckduckgo"
        assert config.TAVILY_API_KEY is None
        assert config.VECTOR_DIMENSION == 1536
        assert config.L1_RETRIEVAL_LIMIT == 100
        assert config.L3_FINAL_CONTEXT_LIMIT == 5

    def test_env_var_overrides_llm_provider(self, monkeypatch):
        """LLM_PROVIDER env var overrides the default."""
        monkeypatch.setenv("LLM_PROVIDER", "gemini")

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)
        assert config.LLM_PROVIDER == "gemini"

    def test_env_var_overrides_embedding_provider(self, monkeypatch):
        """EMBEDDING_PROVIDER env var overrides the default."""
        monkeypatch.setenv("EMBEDDING_PROVIDER", "ollama")

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)
        assert config.EMBEDDING_PROVIDER == "ollama"

    def test_env_var_overrides_qdrant_path(self, monkeypatch):
        """QDRANT_PATH env var overrides the default."""
        monkeypatch.setenv("QDRANT_PATH", "/tmp/test_qdrant")

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)
        assert config.QDRANT_PATH == "/tmp/test_qdrant"

    def test_env_var_overrides_web_search_provider(self, monkeypatch):
        """WEB_SEARCH_PROVIDER env var overrides the default (tavily requires its API key)."""
        monkeypatch.setenv("WEB_SEARCH_PROVIDER", "tavily")
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key-override")

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)
        assert config.WEB_SEARCH_PROVIDER == "tavily"

    def test_tavily_provider_without_api_key_raises_configuration_error(
        self, monkeypatch
    ):
        """Selecting tavily as WEB_SEARCH_PROVIDER without TAVILY_API_KEY raises RagConfigurationError."""
        monkeypatch.setenv("WEB_SEARCH_PROVIDER", "tavily")
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)

        from advanced_rag.config import RagConfig, RagConfigurationError

        with pytest.raises(RagConfigurationError, match="TAVILY_API_KEY"):
            RagConfig(_env_file=None)

    def test_invalid_web_search_provider_raises_validation_error(self, monkeypatch):
        """An unrecognised WEB_SEARCH_PROVIDER value raises ValidationError."""
        monkeypatch.setenv("WEB_SEARCH_PROVIDER", "bing")

        from advanced_rag.config import RagConfig
        from pydantic import ValidationError

        with pytest.raises(ValidationError):
            RagConfig(_env_file=None)

    def test_tavily_api_key_loaded_from_env(self, monkeypatch):
        """TAVILY_API_KEY is correctly loaded from the environment when set."""
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key-abc123")

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)
        assert config.TAVILY_API_KEY == "tvly-test-key-abc123"

    def test_numeric_fields_coerced_from_env_strings(self, monkeypatch):
        """String env vars for integer fields are coerced to int."""
        monkeypatch.setenv("L1_RETRIEVAL_LIMIT", "50")
        monkeypatch.setenv("L3_FINAL_CONTEXT_LIMIT", "10")

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)
        assert isinstance(config.L1_RETRIEVAL_LIMIT, int)
        assert config.L1_RETRIEVAL_LIMIT == 50
        assert isinstance(config.L3_FINAL_CONTEXT_LIMIT, int)
        assert config.L3_FINAL_CONTEXT_LIMIT == 10

    def test_qdrant_collection_override(self, monkeypatch):
        """QDRANT_COLLECTION env var overrides the default."""
        monkeypatch.setenv("QDRANT_COLLECTION", "my_custom_collection")

        from advanced_rag.config import RagConfig

        config = RagConfig(_env_file=None)
        assert config.QDRANT_COLLECTION == "my_custom_collection"


class TestChunkMetadata:
    """Tests for the ChunkMetadata Pydantic V2 model."""

    def test_valid_creation_with_all_fields(self):
        """ChunkMetadata is created correctly when all fields are provided."""
        from advanced_rag.core.schemas import ChunkMetadata

        meta = ChunkMetadata(
            doc_id="report_2024.pdf",
            chunk_id="550e8400-e29b-41d4-a716-446655440000",
            heading_path="# Introduction > ## Background",
            content_type="raw",
            token_count=256,
        )
        assert meta.doc_id == "report_2024.pdf"
        assert meta.chunk_id == "550e8400-e29b-41d4-a716-446655440000"
        assert meta.heading_path == "# Introduction > ## Background"
        assert meta.content_type == "raw"
        assert meta.token_count == 256

    def test_default_content_type_is_raw(self):
        """content_type defaults to 'raw' when not provided."""
        from advanced_rag.core.schemas import ChunkMetadata

        meta = ChunkMetadata(doc_id="doc.pdf", chunk_id="abc-123", token_count=100)
        assert meta.content_type == "raw"

    def test_heading_path_defaults_to_none(self):
        """heading_path is None when not provided."""
        from advanced_rag.core.schemas import ChunkMetadata

        meta = ChunkMetadata(doc_id="doc.pdf", chunk_id="abc-123", token_count=100)
        assert meta.heading_path is None

    def test_heading_path_accepts_explicit_none(self):
        """heading_path can be explicitly set to None."""
        from advanced_rag.core.schemas import ChunkMetadata

        meta = ChunkMetadata(
            doc_id="doc.pdf", chunk_id="abc-123", heading_path=None, token_count=100
        )
        assert meta.heading_path is None

    def test_all_documented_content_types_accepted(self):
        """All documented content_type string values are accepted without error."""
        from advanced_rag.core.schemas import ChunkMetadata

        for ct in ["raw", "summary", "raptor_node", "web_search"]:
            meta = ChunkMetadata(
                doc_id="doc.pdf", chunk_id="abc-123", content_type=ct, token_count=50
            )
            assert meta.content_type == ct

    def test_missing_doc_id_raises_validation_error(self):
        """Creating ChunkMetadata without doc_id raises ValidationError."""
        from advanced_rag.core.schemas import ChunkMetadata

        with pytest.raises(ValidationError):
            ChunkMetadata(chunk_id="abc-123", token_count=100)  # type: ignore[call-arg]

    def test_missing_chunk_id_raises_validation_error(self):
        """Creating ChunkMetadata without chunk_id raises ValidationError."""
        from advanced_rag.core.schemas import ChunkMetadata

        with pytest.raises(ValidationError):
            ChunkMetadata(doc_id="doc.pdf", token_count=100)  # type: ignore[call-arg]

    def test_missing_token_count_raises_validation_error(self):
        """Creating ChunkMetadata without token_count raises ValidationError."""
        from advanced_rag.core.schemas import ChunkMetadata

        with pytest.raises(ValidationError):
            ChunkMetadata(doc_id="doc.pdf", chunk_id="abc-123")  # type: ignore[call-arg]

    def test_non_numeric_token_count_raises_validation_error(self):
        """A non-numeric string for token_count raises ValidationError."""
        from advanced_rag.core.schemas import ChunkMetadata

        with pytest.raises(ValidationError):
            ChunkMetadata(
                doc_id="doc.pdf",
                chunk_id="abc-123",
                token_count="not-an-int",  # type: ignore[arg-type]
            )

    def test_invalid_content_type_raises_validation_error(self):
        """An unrecognised content_type value raises ValidationError (Literal enforcement)."""
        from advanced_rag.core.schemas import ChunkMetadata

        with pytest.raises(ValidationError):
            ChunkMetadata(
                doc_id="doc.pdf",
                chunk_id="abc-123",
                content_type="invalid_type",  # type: ignore[arg-type]
                token_count=100,
            )

    def test_model_dump_returns_plain_dict(self):
        """model_dump() returns a plain dict conforming to Pydantic V2 API."""
        from advanced_rag.core.schemas import ChunkMetadata

        meta = ChunkMetadata(doc_id="doc.pdf", chunk_id="abc-123", token_count=100)
        result = meta.model_dump()

        assert isinstance(result, dict)
        assert result["doc_id"] == "doc.pdf"
        assert result["chunk_id"] == "abc-123"
        assert result["token_count"] == 100
        assert result["heading_path"] is None
        assert result["content_type"] == "raw"


class TestAgentState:
    """Tests for the AgentState TypedDict."""

    def test_agent_state_creation_with_all_fields(self):
        """AgentState dict can be constructed with all required fields."""
        from langchain_core.documents import Document

        from advanced_rag.core.state import AgentState

        state: AgentState = {
            "question": "What is retrieval-augmented generation?",
            "documents": [
                Document(page_content="RAG combines retrieval with generation.")
            ],
            "web_fallback": False,
            "generation": "",
            "retries": 0,
        }

        assert state["question"] == "What is retrieval-augmented generation?"
        assert len(state["documents"]) == 1
        assert (
            state["documents"][0].page_content
            == "RAG combines retrieval with generation."
        )
        assert state["web_fallback"] is False
        assert state["generation"] == ""
        assert state["retries"] == 0

    def test_agent_state_has_exactly_five_fields(self):
        """AgentState defines exactly the five canonical fields from the blueprint."""
        from advanced_rag.core.state import AgentState

        expected_keys = {
            "question",
            "documents",
            "web_fallback",
            "generation",
            "retries",
        }
        assert set(AgentState.__annotations__.keys()) == expected_keys

    def test_agent_state_scalar_field_type_annotations(self):
        """AgentState scalar fields carry the correct type annotations."""
        from advanced_rag.core.state import AgentState

        annotations = AgentState.__annotations__
        assert annotations["question"] is str
        assert annotations["web_fallback"] is bool
        assert annotations["generation"] is str
        assert annotations["retries"] is int

    def test_agent_state_documents_annotated_as_list_of_document(self):
        """AgentState documents field uses Annotated[list[Document], operator.add] for LangGraph append semantics."""
        import operator
        from typing import Annotated, get_args, get_origin

        from langchain_core.documents import Document

        from advanced_rag.core.state import AgentState

        ann = AgentState.__annotations__["documents"]
        assert get_origin(ann) is Annotated
        type_arg, reducer = get_args(ann)
        assert type_arg == list[Document]
        assert reducer is operator.add

    def test_agent_state_supports_non_zero_retries_and_web_fallback(self):
        """AgentState correctly stores non-default retry count and web_fallback=True."""

        from advanced_rag.core.state import AgentState

        state: AgentState = {
            "question": "Who wrote Hamlet?",
            "documents": [],
            "web_fallback": True,
            "generation": "Shakespeare wrote Hamlet.",
            "retries": 3,
        }

        assert state["web_fallback"] is True
        assert state["retries"] == 3
        assert state["generation"] == "Shakespeare wrote Hamlet."
