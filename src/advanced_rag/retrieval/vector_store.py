"""Abstract vector store interface and Qdrant implementation."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointIdsList, PointStruct, VectorParams

from advanced_rag.config import RagConfig
from advanced_rag.core.schemas import Chunk, ChunkMetadata


class VectorDatabaseError(Exception):
    """Raised when a vector database operation fails."""


@dataclass
class SearchResult:
    """A single result from a vector similarity search.

    Attributes:
        content: The text content of the matched chunk.
        metadata: The :class:`~advanced_rag.core.schemas.ChunkMetadata` of the chunk.
        score: Cosine similarity score returned by Qdrant (higher is more similar).
    """

    content: str
    metadata: ChunkMetadata
    score: float


class BaseVectorStore(ABC):
    """Abstract base class defining the vector store contract.

    All concrete implementations must provide :meth:`upsert`, :meth:`search`,
    and :meth:`delete`.
    """

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Persist chunks and their embedding vectors.

        Args:
            chunks: Chunk objects containing text content and metadata.
            embeddings: Dense float vectors in the same order as *chunks*.
        """

    @abstractmethod
    def search(self, query_vector: list[float], limit: int) -> list[SearchResult]:
        """Perform a nearest-neighbour search.

        Args:
            query_vector: Query embedding vector.
            limit: Maximum number of results to return.

        Returns:
            Ordered list of :class:`SearchResult` objects (highest score first).
        """

    @abstractmethod
    def delete(self, chunk_ids: list[str]) -> None:
        """Remove chunks by their IDs.

        Args:
            chunk_ids: List of ``chunk_id`` UUID strings to delete.
        """


class QdrantVectorStore(BaseVectorStore):
    """Qdrant-backed vector store initialised from :class:`~advanced_rag.config.RagConfig`.

    Supports both in-memory (``QDRANT_PATH=":memory:"``) and on-disk storage.
    The collection is created automatically on first use if it does not exist.

    Attributes:
        _client: The underlying :class:`qdrant_client.QdrantClient` instance.
        _collection: The Qdrant collection name from config.

    Example:
        >>> store = QdrantVectorStore(config=RagConfig(), vector_size=1536)
        >>> store.upsert(chunks, embeddings)
        >>> results = store.search(query_vector, limit=5)
    """

    def __init__(self, config: RagConfig, vector_size: int = 1536) -> None:
        """Initialise the Qdrant client and ensure the collection exists.

        Args:
            config: Application configuration providing ``QDRANT_PATH`` and
                ``QDRANT_COLLECTION``.
            vector_size: Dimensionality of the embedding vectors stored in this
                collection. Must match the output of the configured embedder.

        Raises:
            VectorDatabaseError: If the Qdrant client cannot be created or the
                collection cannot be verified / created.
        """
        try:
            self._client = QdrantClient(path=config.QDRANT_PATH)
            self._collection: str = config.QDRANT_COLLECTION

            if not self._client.collection_exists(self._collection):
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config=VectorParams(
                        size=vector_size,
                        distance=Distance.COSINE,
                    ),
                )
        except VectorDatabaseError:
            raise
        except Exception as exc:
            raise VectorDatabaseError(
                f"Failed to initialise Qdrant (path='{config.QDRANT_PATH}'): {exc}"
            ) from exc

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Store chunk vectors in the Qdrant collection.

        Args:
            chunks: Chunk objects to persist.
            embeddings: Embedding vectors aligned with *chunks*.

        Raises:
            VectorDatabaseError: If the Qdrant upsert operation fails.
        """
        if not chunks:
            return
        try:
            points = [
                PointStruct(
                    id=chunk.metadata.chunk_id,
                    vector=embedding,
                    payload={**chunk.metadata.model_dump(), "content": chunk.content},
                )
                for chunk, embedding in zip(chunks, embeddings)
            ]
            self._client.upsert(collection_name=self._collection, points=points)
        except Exception as exc:
            raise VectorDatabaseError(f"Upsert failed: {exc}") from exc

    def search(self, query_vector: list[float], limit: int) -> list[SearchResult]:
        """Run a cosine-similarity search against the collection.

        Args:
            query_vector: The query embedding vector.
            limit: Maximum number of results to return.

        Returns:
            Ordered list of :class:`SearchResult` (highest similarity first).

        Raises:
            VectorDatabaseError: If the Qdrant search operation fails.
        """
        try:
            scored_points = self._client.search(
                collection_name=self._collection,
                query_vector=query_vector,
                limit=limit,
            )
            return [
                SearchResult(
                    content=p.payload.get("content", ""),
                    metadata=ChunkMetadata(
                        **{k: v for k, v in p.payload.items() if k != "content"}
                    ),
                    score=p.score,
                )
                for p in scored_points
            ]
        except Exception as exc:
            raise VectorDatabaseError(f"Search failed: {exc}") from exc

    def delete(self, chunk_ids: list[str]) -> None:
        """Remove points from the collection by chunk ID.

        Args:
            chunk_ids: List of UUID strings identifying the chunks to remove.

        Raises:
            VectorDatabaseError: If the Qdrant delete operation fails.
        """
        if not chunk_ids:
            return
        try:
            self._client.delete(
                collection_name=self._collection,
                points_selector=PointIdsList(points=chunk_ids),
            )
        except Exception as exc:
            raise VectorDatabaseError(f"Delete failed: {exc}") from exc
