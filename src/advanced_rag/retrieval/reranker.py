"""Retrieval middleware: RRF fusion and cross-encoder reranking."""

from __future__ import annotations

from sentence_transformers import CrossEncoder

from advanced_rag.retrieval.vector_store import SearchResult


def compute_rrf(
    dense_ranks: list[SearchResult],
    sparse_ranks: list[SearchResult],
    k: int = 60,
) -> list[SearchResult]:
    """Merge two ranked result lists using Reciprocal Rank Fusion (RRF).

    Each result's RRF score is the sum of 1/(k + rank) across every list in
    which it appears (1-indexed).  Results are returned sorted by descending
    total score.

    Args:
        dense_ranks: Results from a dense (embedding) search, best first.
        sparse_ranks: Results from a sparse (BM25/keyword) search, best first.
        k: Smoothing constant that reduces the impact of top-ranked documents.
            Standard default is 60.

    Returns:
        De-duplicated list of :class:`~advanced_rag.retrieval.vector_store.SearchResult`
        sorted by descending RRF score.
    """
    scores: dict[str, float] = {}
    result_map: dict[str, SearchResult] = {}

    for rank, result in enumerate(dense_ranks, start=1):
        cid = result.metadata.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        result_map[cid] = result

    for rank, result in enumerate(sparse_ranks, start=1):
        cid = result.metadata.chunk_id
        scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
        result_map[cid] = result

    sorted_ids = sorted(scores, key=lambda cid: scores[cid], reverse=True)
    return [result_map[cid] for cid in sorted_ids]


class CrossEncoderReranker:
    """Reranks a candidate list using a local sentence-transformers cross-encoder.

    The cross-encoder scores each (query, passage) pair jointly, providing
    substantially better relevance signal than bi-encoder dot-product scores
    at the cost of higher latency.

    Attributes:
        _model: The loaded :class:`sentence_transformers.CrossEncoder` model.

    Example:
        >>> reranker = CrossEncoderReranker()
        >>> top_results = reranker.rerank(query, candidates, top_k=5)
    """

    DEFAULT_MODEL: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        """Load the cross-encoder model.

        Args:
            model_name: HuggingFace model identifier for the cross-encoder.
                Defaults to a lightweight MS-MARCO fine-tuned model.
        """
        self._model: CrossEncoder = CrossEncoder(model_name)

    def rerank(
        self,
        query: str,
        results: list[SearchResult],
        top_k: int,
    ) -> list[SearchResult]:
        """Score and rerank *results* by cross-encoder relevance to *query*.

        Args:
            query: The original user query string.
            results: Candidate :class:`~advanced_rag.retrieval.vector_store.SearchResult`
                objects to rerank.
            top_k: Maximum number of results to return.

        Returns:
            Up to *top_k* results sorted by descending cross-encoder score.
        """
        if not results:
            return []

        pairs = [[query, r.content] for r in results]
        scores = self._model.predict(pairs)

        scored = sorted(zip(scores, results), key=lambda x: x[0], reverse=True)
        return [r for _, r in scored[:top_k]]
