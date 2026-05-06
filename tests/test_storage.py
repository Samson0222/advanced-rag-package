"""Tests for Phase 2 retrieval storage: BaseVectorStore and QdrantVectorStore."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest


class TestBaseVectorStore:
    """Tests that BaseVectorStore enforces the abstract interface."""

    def test_cannot_instantiate_abstract_base(self) -> None:
        """BaseVectorStore cannot be instantiated directly."""
        from advanced_rag.retrieval.vector_store import BaseVectorStore

        with pytest.raises(TypeError):
            BaseVectorStore()  # type: ignore[abstract]

    def test_concrete_subclass_must_implement_upsert(self) -> None:
        """A subclass missing upsert cannot be instantiated."""
        from advanced_rag.retrieval.vector_store import BaseVectorStore, SearchResult

        class Incomplete(BaseVectorStore):
            def search(
                self, query_vector: list[float], limit: int
            ) -> list[SearchResult]:
                return []

            def delete(self, chunk_ids: list[str]) -> None:
                pass

        with pytest.raises(TypeError):
            Incomplete()  # type: ignore[abstract]

    def test_concrete_subclass_with_all_methods_instantiates(self) -> None:
        """A subclass implementing all three abstract methods can be instantiated."""
        from advanced_rag.core.schemas import Chunk
        from advanced_rag.retrieval.vector_store import BaseVectorStore, SearchResult

        class Complete(BaseVectorStore):
            def upsert(
                self, chunks: list[Chunk], embeddings: list[list[float]]
            ) -> None:
                pass

            def search(
                self, query_vector: list[float], limit: int
            ) -> list[SearchResult]:
                return []

            def delete(self, chunk_ids: list[str]) -> None:
                pass

        store = Complete()
        assert isinstance(store, BaseVectorStore)


class TestQdrantVectorStore:
    """Tests for QdrantVectorStore using a mocked qdrant_client."""

    def _make_config(self, **kwargs):  # type: ignore[no-untyped-def]
        from advanced_rag.config import RagConfig

        return RagConfig(_env_file=None, **kwargs)

    def _make_store_with_mock(
        self, mock_client_cls: Mock, collection_exists: bool = False
    ):  # type: ignore[no-untyped-def]
        """Helper: build QdrantVectorStore with a mock client that controls collection_exists."""
        mock_client = Mock()
        mock_client_cls.return_value = mock_client
        mock_client.collection_exists.return_value = collection_exists
        return mock_client

    # ── Initialisation ──────────────────────────────────────────────────────

    def test_init_creates_qdrant_client(self) -> None:
        """QdrantVectorStore.__init__ creates a QdrantClient instance."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = Mock()
            mock_cls.return_value = mock_client
            mock_client.collection_exists.return_value = True

            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            QdrantVectorStore(config=self._make_config())

        mock_cls.assert_called_once()

    def test_init_creates_collection_when_missing(self) -> None:
        """create_collection is called when the collection does not yet exist."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=False)
            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            QdrantVectorStore(config=self._make_config())

        mock_client.create_collection.assert_called_once()

    def test_init_skips_create_collection_when_already_exists(self) -> None:
        """create_collection is NOT called when the collection already exists."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            QdrantVectorStore(config=self._make_config())

        mock_client.create_collection.assert_not_called()

    def test_init_uses_qdrant_path_from_config(self) -> None:
        """QdrantClient is initialised using the QDRANT_PATH from RagConfig."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = Mock()
            mock_cls.return_value = mock_client
            mock_client.collection_exists.return_value = True

            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            config = self._make_config(QDRANT_PATH=":memory:")
            QdrantVectorStore(config=config)

        call_kwargs = mock_cls.call_args
        path_arg = call_kwargs.kwargs.get("path") or (
            call_kwargs.args[0] if call_kwargs.args else None
        )
        assert path_arg == ":memory:"

    def test_init_failure_raises_vector_database_error(self) -> None:
        """If QdrantClient raises, __init__ raises VectorDatabaseError."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_cls.side_effect = RuntimeError("connection refused")
            from advanced_rag.retrieval.vector_store import (
                QdrantVectorStore,
                VectorDatabaseError,
            )

            with pytest.raises(VectorDatabaseError):
                QdrantVectorStore(config=self._make_config())

    # ── upsert ──────────────────────────────────────────────────────────────

    def test_upsert_calls_qdrant_upsert(self) -> None:
        """upsert() calls the underlying client's upsert method once."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            from advanced_rag.core.schemas import Chunk, ChunkMetadata
            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            store = QdrantVectorStore(config=self._make_config())
            chunk = Chunk(
                content="Some text",
                metadata=ChunkMetadata(
                    doc_id="doc.pdf",
                    chunk_id="550e8400-e29b-41d4-a716-446655440001",
                    token_count=2,
                ),
            )
            store.upsert([chunk], [[0.1, 0.2, 0.3]])

        mock_client.upsert.assert_called_once()

    def test_upsert_empty_chunks_skips_qdrant_call(self) -> None:
        """upsert() with empty lists does not call the Qdrant client."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            store = QdrantVectorStore(config=self._make_config())
            store.upsert([], [])

        mock_client.upsert.assert_not_called()

    def test_upsert_passes_correct_collection_name(self) -> None:
        """upsert() passes the configured collection name to Qdrant."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            from advanced_rag.core.schemas import Chunk, ChunkMetadata
            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            config = self._make_config(QDRANT_COLLECTION="my_collection")
            store = QdrantVectorStore(config=config)
            chunk = Chunk(
                content="text",
                metadata=ChunkMetadata(
                    doc_id="d.pdf",
                    chunk_id="550e8400-e29b-41d4-a716-446655440002",
                    token_count=1,
                ),
            )
            store.upsert([chunk], [[0.5]])

        call_kwargs = mock_client.upsert.call_args
        collection_arg = (
            call_kwargs.kwargs.get("collection_name") or call_kwargs.args[0]
        )
        assert collection_arg == "my_collection"

    def test_upsert_qdrant_error_raises_vector_database_error(self) -> None:
        """A Qdrant error during upsert raises VectorDatabaseError."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            mock_client.upsert.side_effect = RuntimeError("write error")

            from advanced_rag.core.schemas import Chunk, ChunkMetadata
            from advanced_rag.retrieval.vector_store import (
                QdrantVectorStore,
                VectorDatabaseError,
            )

            store = QdrantVectorStore(config=self._make_config())
            chunk = Chunk(
                content="text",
                metadata=ChunkMetadata(
                    doc_id="d.pdf",
                    chunk_id="550e8400-e29b-41d4-a716-446655440003",
                    token_count=1,
                ),
            )
            with pytest.raises(VectorDatabaseError):
                store.upsert([chunk], [[0.1]])

    # ── search ───────────────────────────────────────────────────────────────

    def test_search_returns_list_of_search_results(self) -> None:
        """search() returns a list[SearchResult] mapped from Qdrant's ScoredPoint."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)

            scored_point = Mock()
            scored_point.score = 0.95
            scored_point.payload = {
                "doc_id": "doc.pdf",
                "chunk_id": "550e8400-e29b-41d4-a716-446655440004",
                "heading_path": None,
                "content_type": "raw",
                "token_count": 10,
                "content": "retrieved text",
            }
            mock_client.search.return_value = [scored_point]

            from advanced_rag.retrieval.vector_store import (
                QdrantVectorStore,
                SearchResult,
            )

            store = QdrantVectorStore(config=self._make_config())
            results = store.search(query_vector=[0.1, 0.2, 0.3], limit=5)

        assert len(results) == 1
        assert isinstance(results[0], SearchResult)
        assert results[0].score == pytest.approx(0.95)
        assert results[0].content == "retrieved text"

    def test_search_passes_limit_to_qdrant(self) -> None:
        """search() forwards the limit parameter to the Qdrant client."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            mock_client.search.return_value = []

            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            store = QdrantVectorStore(config=self._make_config())
            store.search(query_vector=[0.1], limit=7)

        call_kwargs = mock_client.search.call_args
        limit_arg = call_kwargs.kwargs.get("limit")
        assert limit_arg == 7

    def test_search_qdrant_error_raises_vector_database_error(self) -> None:
        """A Qdrant error during search raises VectorDatabaseError."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            mock_client.search.side_effect = RuntimeError("index error")

            from advanced_rag.retrieval.vector_store import (
                QdrantVectorStore,
                VectorDatabaseError,
            )

            store = QdrantVectorStore(config=self._make_config())
            with pytest.raises(VectorDatabaseError):
                store.search(query_vector=[0.1], limit=5)

    def test_search_empty_results_returns_empty_list(self) -> None:
        """search() returns [] when Qdrant returns no matches."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            mock_client.search.return_value = []

            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            store = QdrantVectorStore(config=self._make_config())
            results = store.search(query_vector=[0.1, 0.2], limit=5)

        assert results == []

    # ── delete ───────────────────────────────────────────────────────────────

    def test_delete_calls_qdrant_delete(self) -> None:
        """delete() calls the underlying client's delete method once."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)

            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            store = QdrantVectorStore(config=self._make_config())
            store.delete(["550e8400-e29b-41d4-a716-446655440005"])

        mock_client.delete.assert_called_once()

    def test_delete_empty_list_skips_qdrant_call(self) -> None:
        """delete() with an empty list does not call the Qdrant client."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)

            from advanced_rag.retrieval.vector_store import QdrantVectorStore

            store = QdrantVectorStore(config=self._make_config())
            store.delete([])

        mock_client.delete.assert_not_called()

    def test_delete_qdrant_error_raises_vector_database_error(self) -> None:
        """A Qdrant error during delete raises VectorDatabaseError."""
        with patch("advanced_rag.retrieval.vector_store.QdrantClient") as mock_cls:
            mock_client = self._make_store_with_mock(mock_cls, collection_exists=True)
            mock_client.delete.side_effect = RuntimeError("delete error")

            from advanced_rag.retrieval.vector_store import (
                QdrantVectorStore,
                VectorDatabaseError,
            )

            store = QdrantVectorStore(config=self._make_config())
            with pytest.raises(VectorDatabaseError):
                store.delete(["some-id"])

    # ── SearchResult ─────────────────────────────────────────────────────────

    def test_search_result_has_content_metadata_score(self) -> None:
        """SearchResult has content, metadata, and score attributes."""
        from advanced_rag.core.schemas import ChunkMetadata
        from advanced_rag.retrieval.vector_store import SearchResult

        meta = ChunkMetadata(doc_id="d.pdf", chunk_id="abc-123", token_count=5)
        result = SearchResult(content="text", metadata=meta, score=0.8)

        assert result.content == "text"
        assert result.metadata is meta
        assert result.score == pytest.approx(0.8)

    def test_vector_database_error_is_importable(self) -> None:
        """VectorDatabaseError is a proper Exception subclass."""
        from advanced_rag.retrieval.vector_store import VectorDatabaseError

        assert issubclass(VectorDatabaseError, Exception)
