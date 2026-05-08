"""Retrieval middleware: RRF fusion and cross-encoder reranking."""

from __future__ import annotations

import logging

from sentence_transformers import CrossEncoder

from advanced_rag.config import RagConfig
from advanced_rag.retrieval.vector_store import SearchResult

logger = logging.getLogger(__name__)


def compute_rrf(
    *ranked_lists: list[SearchResult],
    k: int = 60,
) -> list[SearchResult]:
    """Merge N ranked result lists using Reciprocal Rank Fusion (RRF).

    Each result's RRF score is the sum of ``1 / (k + rank)`` across every list
    in which it appears (1-indexed).  Results are returned sorted by descending
    total score, and each result's ``.score`` attribute is overwritten with the
    computed RRF value so downstream nodes see the merged confidence level.

    Accepts any number of ranked lists, making it suitable for both the standard
    two-list case (dense + sparse) and multi-query expansion scenarios where
    each query variant contributes its own ranked list.

    Args:
        *ranked_lists: One or more ranked :class:`~advanced_rag.retrieval.vector_store.SearchResult`
            lists, each ordered best-first (e.g. dense results, sparse results,
            or per-variant retrieval results in MQE mode).
        k: Smoothing constant that reduces the impact of top-ranked documents.
            Standard default is 60.

    Returns:
        De-duplicated list of :class:`~advanced_rag.retrieval.vector_store.SearchResult`
        sorted by descending RRF score, with ``.score`` set to the RRF value.
        Returns an empty list when no input lists are provided.
    """
    scores: dict[str, float] = {}
    result_map: dict[str, SearchResult] = {}

    for ranked in ranked_lists:
        for rank, result in enumerate(ranked, start=1):
            cid = result.metadata.chunk_id
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
            result_map[cid] = result

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)

    merged: list[SearchResult] = []
    for cid in sorted_ids:
        result = result_map[cid]
        result.score = scores[cid]
        merged.append(result)
    return merged


class CrossEncoderReranker:
    """Reranks a candidate list using a local sentence-transformers cross-encoder.

    The cross-encoder scores each (query, passage) pair jointly, providing
    substantially better relevance signal than bi-encoder dot-product scores
    at the cost of higher latency.  The model is loaded lazily on first use to
    avoid blocking the main thread during object instantiation.  Predictions are
    processed in batches to bound peak memory usage.

    Attributes:
        _model_name: HuggingFace identifier for the cross-encoder, sourced from config.
        _model: Cached :class:`sentence_transformers.CrossEncoder`, or ``None``
            until first use.

    Example:
        >>> reranker = CrossEncoderReranker(config)
        >>> top_results = reranker.rerank(query, candidates, top_k=5)
    """

    def __init__(self, config: RagConfig) -> None:
        """Store the model name from config; the model itself is loaded on first rerank call.

        Args:
            config: Application config supplying ``CROSS_ENCODER_MODEL``.
        """
        self._model_name = config.CROSS_ENCODER_MODEL
        self._model: CrossEncoder | None = None

    @property
    def _loaded_model(self) -> CrossEncoder:
        """Load and cache the CrossEncoder model on first access.

        Returns:
            The loaded :class:`sentence_transformers.CrossEncoder` instance.
        """
        if self._model is None:
            self._model = CrossEncoder(self._model_name)
        return self._model

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int,
        batch_size: int = 32,
    ) -> list[SearchResult]:
        """Score and rerank *results* by cross-encoder relevance to *query*.

        Pairs are processed in batches of *batch_size* to limit peak GPU/CPU
        memory usage when the candidate list is large.

        Args:
            query: The original user query string.
            results: Candidate :class:`~advanced_rag.retrieval.vector_store.SearchResult`
                objects to rerank.
            top_k: Maximum number of results to return.
            batch_size: Number of (query, passage) pairs per prediction batch.
                Defaults to 32.

        Returns:
            Up to *top_k* results sorted by descending cross-encoder score.
        """
        if not results:
            return []

        pairs = [[query, r.content] for r in results]

        all_scores: list[float] = []
        for i in range(0, len(pairs), batch_size):
            batch = pairs[i : i + batch_size]
            batch_scores = self._loaded_model.predict(batch)
            all_scores.extend(batch_scores)

        scored = sorted(zip(all_scores, results), key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]
