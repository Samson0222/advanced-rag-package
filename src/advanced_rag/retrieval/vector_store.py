"""Abstract vector store interface and Qdrant implementation."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

from fastembed import SparseTextEmbedding
from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    FilterSelector,
    MatchValue,
    PointIdsList,
    PointStruct,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from advanced_rag.config import RagConfig
from advanced_rag.core.schemas import Chunk, ChunkMetadata

logger = logging.getLogger(__name__)


class VectorDatabaseError(Exception):
    """Raised when a vector database operation fails."""


@dataclass
class CollectionInfo:
    """Summary of what is currently stored in a Qdrant collection.

    Attributes:
        total_chunks: Total number of points in the collection.
        doc_counts: Mapping of doc_id to chunk count for each ingested document.
    """

    total_chunks: int
    doc_counts: dict[str, int]


@dataclass
class SearchResult:
    """A single result from a vector similarity search.

    Attributes:
        content: The text content of the matched chunk.
        metadata: The :class:`~advanced_rag.core.schemas.ChunkMetadata` of the chunk.
        score: Similarity score (cosine for dense, RRF-merged after fusion).
    """

    content: str
    metadata: ChunkMetadata
    score: float


class BaseVectorStore(ABC):
    """Abstract base class defining the vector store contract.

    All concrete implementations must provide :meth:`upsert`, :meth:`search`,
    :meth:`sparse_search`, and :meth:`delete`.
    """

    @abstractmethod
    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Persist chunks with their dense embedding vectors.

        Args:
            chunks: Chunk objects containing text content and metadata.
            embeddings: Dense float vectors in the same order as *chunks*.
        """

    @abstractmethod
    def search(self, query_vector: list[float], limit: int) -> list[SearchResult]:
        """Perform a dense nearest-neighbour search.

        Args:
            query_vector: Query embedding vector.
            limit: Maximum number of results to return.

        Returns:
            Ordered list of :class:`SearchResult` objects (highest score first).
        """

    @abstractmethod
    def sparse_search(self, query: str, limit: int) -> list[SearchResult]:
        """Perform a native sparse (BM25/SPLADE) keyword search.

        Args:
            query: Raw query string; sparse embeddings are generated internally.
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

    @abstractmethod
    def delete_by_source(self, source_path: str) -> None:
        """Remove all chunks belonging to a source document.

        Args:
            source_path: File path or filename of the source document.
                Implementations should match on the basename only.
        """


class QdrantVectorStore(BaseVectorStore):
    """Qdrant-backed vector store with true hybrid search (dense + sparse).

    The collection stores two named vector types:
    - ``"dense"``: cosine-similarity vectors from a text embedder.
    - ``"sparse"``: BM25 sparse vectors generated via fastembed.

    Supports both in-memory (``QDRANT_PATH=":memory:"``) and on-disk storage.
    The collection is created automatically on first use if it does not exist.

    Attributes:
        _client: The underlying :class:`qdrant_client.QdrantClient` instance.
        _collection: The Qdrant collection name from config.
        _sparse_model: fastembed :class:`SparseTextEmbedding` for BM25 encoding.

    Example:
        >>> store = QdrantVectorStore(config=RagConfig())
        >>> store.upsert(chunks, embeddings)
        >>> dense_results = store.search(query_vector, limit=5)
        >>> sparse_results = store.sparse_search("my query", limit=5)
    """

    SPARSE_MODEL: str = "Qdrant/bm25"

    def __init__(self, config: RagConfig) -> None:
        """Initialise the Qdrant client, sparse model, and ensure the collection exists.

        Args:
            config: Application configuration providing ``QDRANT_PATH``,
                ``QDRANT_COLLECTION``, and ``VECTOR_DIMENSION``.

        Raises:
            VectorDatabaseError: If the Qdrant client cannot be created or the
                collection cannot be verified / created.
        """
        try:
            self._client = QdrantClient(path=config.QDRANT_PATH)
            self._collection: str = config.QDRANT_COLLECTION
            self._vector_dimension: int = config.VECTOR_DIMENSION
            self._sparse_model = SparseTextEmbedding(model_name=self.SPARSE_MODEL)

            if not self._client.collection_exists(self._collection):
                self._client.create_collection(
                    collection_name=self._collection,
                    vectors_config={
                        "dense": VectorParams(
                            size=self._vector_dimension,
                            distance=Distance.COSINE,
                        )
                    },
                    sparse_vectors_config={
                        "sparse": SparseVectorParams(
                            index=SparseIndexParams(on_disk=False)
                        )
                    },
                )
        except VectorDatabaseError:
            raise
        except Exception as exc:
            raise VectorDatabaseError(
                f"Failed to initialise Qdrant (path='{config.QDRANT_PATH}'): {exc}"
            ) from exc

    def upsert(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """Store chunk vectors (dense + sparse) in the Qdrant collection.

        Sparse embeddings are generated automatically from chunk content via the
        internal fastembed BM25 model.

        Args:
            chunks: Chunk objects to persist.
            embeddings: Dense embedding vectors aligned with *chunks*.

        Raises:
            VectorDatabaseError: If the Qdrant upsert operation fails.
        """
        if not chunks:
            return
        try:
            texts = [chunk.content for chunk in chunks]
            sparse_embeddings = list(self._sparse_model.embed(texts))

            points = [
                PointStruct(
                    id=chunk.metadata.chunk_id,
                    vector={
                        "dense": embedding,
                        "sparse": SparseVector(
                            indices=sparse_emb.indices.tolist(),
                            values=sparse_emb.values.tolist(),
                        ),
                    },
                    payload={**chunk.metadata.model_dump(), "content": chunk.content},
                )
                for chunk, embedding, sparse_emb in zip(
                    chunks, embeddings, sparse_embeddings
                )
            ]
            self._client.upsert(collection_name=self._collection, points=points)
        except VectorDatabaseError:
            raise
        except Exception as exc:
            raise VectorDatabaseError(f"Upsert failed: {exc}") from exc

    def search(self, query_vector: list[float], limit: int) -> list[SearchResult]:
        """Run a cosine-similarity search against the dense vector index.

        Args:
            query_vector: The query embedding vector.
            limit: Maximum number of results to return.

        Returns:
            Ordered list of :class:`SearchResult` (highest similarity first).

        Raises:
            VectorDatabaseError: If the Qdrant search operation fails.
        """
        try:
            response = self._client.query_points(
                collection_name=self._collection,
                query=query_vector,
                using="dense",
                limit=limit,
            )
            return [
                SearchResult(
                    content=(safe_payload := p.payload or {}).get("content", ""),
                    metadata=ChunkMetadata.model_validate(
                        {k: v for k, v in safe_payload.items() if k != "content"},
                        from_attributes=True,
                    ),
                    score=p.score,
                )
                for p in response.points
            ]
        except Exception as exc:
            raise VectorDatabaseError(f"Search failed: {exc}") from exc

    def sparse_search(self, query: str, limit: int) -> list[SearchResult]:
        """Run a native sparse (BM25) search against the sparse vector index.

        Generates a BM25 sparse embedding for *query* via fastembed and queries
        the collection's ``"sparse"`` named vector index.

        Args:
            query: Raw query string to embed and search.
            limit: Maximum number of results to return.

        Returns:
            Ordered list of :class:`SearchResult` (highest BM25 score first).

        Raises:
            VectorDatabaseError: If the sparse embedding or Qdrant search fails.
        """
        try:
            sparse_embeddings = list(self._sparse_model.embed([query]))
            sparse_emb = sparse_embeddings[0]
            response = self._client.query_points(
                collection_name=self._collection,
                query=SparseVector(
                    indices=sparse_emb.indices.tolist(),
                    values=sparse_emb.values.tolist(),
                ),
                using="sparse",
                limit=limit,
            )
            return [
                SearchResult(
                    content=(safe_payload := p.payload or {}).get("content", ""),
                    metadata=ChunkMetadata.model_validate(
                        {k: v for k, v in safe_payload.items() if k != "content"},
                        from_attributes=True,
                    ),
                    score=p.score,
                )
                for p in response.points
            ]
        except Exception as exc:
            raise VectorDatabaseError(f"Sparse search failed: {exc}") from exc

    def get_collection_info(self) -> CollectionInfo:
        """Return a summary of what is currently stored in the collection.

        Scrolls through all points to collect ``doc_id`` values and tallies
        the chunk count per document.

        Returns:
            :class:`CollectionInfo` with ``total_chunks`` and ``doc_counts``.

        Raises:
            VectorDatabaseError: If the scroll operation fails.
        """
        try:
            doc_counts: dict[str, int] = {}
            offset = None
            while True:
                records, next_offset = self._client.scroll(
                    collection_name=self._collection,
                    with_payload=["doc_id"],
                    limit=1000,
                    offset=offset,
                )
                for record in records:
                    doc_id = (record.payload or {}).get("doc_id", "unknown")
                    doc_counts[doc_id] = doc_counts.get(doc_id, 0) + 1
                if next_offset is None:
                    break
                offset = next_offset
            return CollectionInfo(
                total_chunks=sum(doc_counts.values()),
                doc_counts=doc_counts,
            )
        except Exception as exc:
            raise VectorDatabaseError(f"Failed to read collection info: {exc}") from exc

    def clear(self) -> None:
        """Wipe the entire collection and recreate it with the same schema.

        Useful when switching embedding models (dimension change) or starting
        a fresh ingestion run. All previously stored chunks are permanently lost.

        Raises:
            VectorDatabaseError: If the delete or recreate operation fails.
        """
        try:
            self._client.delete_collection(collection_name=self._collection)
            self._client.create_collection(
                collection_name=self._collection,
                vectors_config={
                    "dense": VectorParams(
                        size=self._vector_dimension,
                        distance=Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    "sparse": SparseVectorParams(
                        index=SparseIndexParams(on_disk=False)
                    )
                },
            )
        except Exception as exc:
            raise VectorDatabaseError(f"Failed to clear collection: {exc}") from exc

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

    def delete_by_source(self, source_path: str) -> None:
        """Remove all chunks belonging to a source document via payload filter.

        Normalises *source_path* to its basename before matching so that both
        ``"/path/to/report.pdf"`` and ``"report.pdf"`` target the same chunks
        (chunks store only the filename in ``doc_id``).

        Args:
            source_path: File path or filename of the source document.

        Raises:
            VectorDatabaseError: If the Qdrant delete operation fails.
        """
        doc_id = Path(source_path).name
        try:
            self._client.delete(
                collection_name=self._collection,
                points_selector=FilterSelector(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="doc_id",
                                match=MatchValue(value=doc_id),
                            )
                        ]
                    )
                ),
            )
        except Exception as exc:
            raise VectorDatabaseError(
                f"delete_by_source failed for '{source_path}': {exc}"
            ) from exc
