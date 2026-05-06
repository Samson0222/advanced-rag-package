"""Query expansion functions and the AdvancedSearcher pipeline."""

from __future__ import annotations

import litellm

from advanced_rag.config import RagConfig
from advanced_rag.ingestion.embedder import LiteLLMEmbedder
from advanced_rag.retrieval.reranker import CrossEncoderReranker, compute_rrf
from advanced_rag.retrieval.vector_store import BaseVectorStore, SearchResult


def expand_query_mqe(
    query: str,
    config: RagConfig,
    n_variants: int = 3,
) -> list[str]:
    """Generate multiple query variations via an LLM (Multi-Query Expansion).

    MQE broadens recall by rephrasing the original question in several ways,
    letting the retriever surface documents that might miss exact-match wording.
    Falls back to ``[query]`` on any LLM error so the pipeline never stalls.

    Args:
        query: The original user query.
        config: Application config providing the LLM model string.
        n_variants: Number of alternative phrasings to generate.

    Returns:
        A list of up to *n_variants* non-empty query strings.  On LLM failure
        the list contains only the original *query*.
    """
    prompt = (
        f"Generate {n_variants} alternative search queries for the question below.\n"
        f"Return ONLY the queries, one per line, with no numbering or extra text.\n\n"
        f"Question: {query}"
    )
    try:
        response = litellm.completion(
            model=config.LLM_PROVIDER,
            messages=[{"role": "user", "content": prompt}],
        )
        raw = response.choices[0].message.content.strip()
        variants = [line.strip() for line in raw.splitlines() if line.strip()]
        return variants[:n_variants] if variants else [query]
    except Exception:
        return [query]


def expand_query_hyde(query: str, config: RagConfig) -> str:
    """Generate a hypothetical document passage via an LLM (HyDE).

    HyDE instructs an LLM to draft a concise answer as if the ideal document
    already existed.  The resulting text is then embedded and used for an
    additional dense search pass, improving semantic alignment between the
    query and retrieved chunks.

    Falls back to the original *query* string on any LLM error.

    Args:
        query: The original user query.
        config: Application config providing the LLM model string.

    Returns:
        A hypothetical passage string, or *query* itself on failure / empty response.
    """
    prompt = (
        f"Write a concise document passage that would perfectly answer the question below.\n"
        f"Be factual and specific.  Do not mention that this is hypothetical.\n\n"
        f"Question: {query}"
    )
    try:
        response = litellm.completion(
            model=config.LLM_PROVIDER,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content.strip()
        return content if content else query
    except Exception:
        return query


class AdvancedSearcher:
    """Full three-layer retrieval pipeline: L1 dual-embedding → L2 RRF → L3 cross-encoder.

    The pipeline works as follows:

    1. **L1 dense search** – embed the original query and retrieve the top
       ``L1_RETRIEVAL_LIMIT`` candidates from the vector store.
    2. **L1 HyDE search** – generate a hypothetical answer via :func:`expand_query_hyde`,
       embed it, and retrieve another candidate set (sparse proxy).
    3. **L2 RRF** – merge the two candidate lists with Reciprocal Rank Fusion.
    4. **L3 cross-encoder** – rerank the merged list and return the top *k* results.

    Attributes:
        _vector_store: Vector store used for L1 retrieval.
        _embedder: Embedder used to vectorise query and HyDE strings.
        _reranker: Cross-encoder reranker for the L3 pass.
        _config: Application configuration.

    Example:
        >>> searcher = AdvancedSearcher(store, embedder, reranker, config)
        >>> results = searcher.search("What is retrieval-augmented generation?")
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: LiteLLMEmbedder,
        reranker: CrossEncoderReranker,
        config: RagConfig,
    ) -> None:
        """Initialise the searcher with its dependency components.

        Args:
            vector_store: Concrete :class:`~advanced_rag.retrieval.vector_store.BaseVectorStore`
                implementation used for L1 retrieval.
            embedder: :class:`~advanced_rag.ingestion.embedder.LiteLLMEmbedder` for
                vectorising queries.
            reranker: :class:`~advanced_rag.retrieval.reranker.CrossEncoderReranker` for
                the L3 reranking pass.
            config: :class:`~advanced_rag.config.RagConfig` controlling retrieval limits
                and LLM provider.
        """
        self._vector_store = vector_store
        self._embedder = embedder
        self._reranker = reranker
        self._config = config

    def search(self, query: str, top_k: int | None = None) -> list[SearchResult]:
        """Run the full retrieval pipeline for a query.

        Args:
            query: The raw user query string.
            top_k: Number of results to return after L3 reranking.  Defaults to
                ``config.L3_FINAL_CONTEXT_LIMIT`` when not provided.

        Returns:
            Ordered list of :class:`~advanced_rag.retrieval.vector_store.SearchResult`
            (highest relevance first), length ≤ *top_k*.
        """
        final_k = top_k if top_k is not None else self._config.L3_FINAL_CONTEXT_LIMIT

        # L1 — dense search with original query embedding
        query_embedding = self._embedder.embed([query])[0]
        dense_results = self._vector_store.search(
            query_vector=query_embedding,
            limit=self._config.L1_RETRIEVAL_LIMIT,
        )

        # L1 — sparse proxy via HyDE embedding
        hyde_doc = expand_query_hyde(query, self._config)
        hyde_embedding = self._embedder.embed([hyde_doc])[0]
        hyde_results = self._vector_store.search(
            query_vector=hyde_embedding,
            limit=self._config.L1_RETRIEVAL_LIMIT,
        )

        # L2 — merge with Reciprocal Rank Fusion
        merged = compute_rrf(dense_results, hyde_results)

        # L3 — cross-encoder reranking
        return self._reranker.rerank(query, merged, top_k=final_k)
