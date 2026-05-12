"""Query expansion functions and the RagSearcher dual-mode pipeline."""

from __future__ import annotations

import asyncio
import logging
from typing import Literal

import litellm
from litellm import Router

from advanced_rag.config import RagConfig
from advanced_rag.ingestion.embedder import LiteLLMEmbedder
from advanced_rag.retrieval.reranker import CrossEncoderReranker, compute_rrf
from advanced_rag.retrieval.vector_store import BaseVectorStore, SearchResult

logger = logging.getLogger(__name__)


def expand_query_mqe(
    query: str,
    config: RagConfig,
    n_variants: int = 3,
    router: Router | None = None,
) -> list[str]:
    """Generate multiple query variations via an LLM (Multi-Query Expansion).

    MQE broadens recall by rephrasing the original question in several ways,
    letting the retriever surface documents that might miss exact-match wording.
    Falls back to ``[query]`` on any LLM error or safety-filter None response.

    Args:
        query: The original user query.
        config: Application config providing the LLM model string.
        n_variants: Number of alternative phrasings to generate.
        router: Optional LiteLLM Router for multi-key load balancing.  When
            provided, ``router.completion()`` is used instead of the module-level
            ``litellm.completion()`` so that rate-limited keys are automatically
            rotated.

    Returns:
        A list of up to *n_variants* non-empty query strings.  On LLM failure
        the list contains only the original *query*.
    """
    prompt = (
        f"Generate {n_variants} alternative search queries for the question below.\n"
        f"Return ONLY the queries, one per line, with no numbering or extra text.\n\n"
        f"Question: {query}"
    )
    complete = router.completion if router is not None else litellm.completion
    try:
        response = complete(
            model=config.LLM_PROVIDER,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        if content is None:
            logger.warning(
                "LLM returned None content during MQE (possible safety filter); "
                "falling back to original query."
            )
            return [query]
        raw = content.strip()
        variants = [line.strip() for line in raw.splitlines() if line.strip()]
        return variants[:n_variants] if variants else [query]
    except Exception:
        return [query]


def expand_query_hyde(
    query: str,
    config: RagConfig,
    router: Router | None = None,
) -> str:
    """Generate a hypothetical document passage via an LLM (HyDE).

    HyDE instructs an LLM to draft a concise answer as if the ideal document
    already existed.  Falls back to the original *query* on any LLM error or
    safety-filter None response.

    Args:
        query: The original user query.
        config: Application config providing the LLM model string.
        router: Optional LiteLLM Router for multi-key load balancing.  When
            provided, ``router.completion()`` is used instead of the module-level
            ``litellm.completion()`` so that rate-limited keys are automatically
            rotated.

    Returns:
        A hypothetical passage string, or *query* itself on failure / empty response.
    """
    prompt = (
        f"Write a concise document passage that would perfectly answer the question below.\n"
        f"Be factual and specific.  Do not mention that this is hypothetical.\n\n"
        f"Question: {query}"
    )
    complete = router.completion if router is not None else litellm.completion
    try:
        response = complete(
            model=config.LLM_PROVIDER,
            messages=[{"role": "user", "content": prompt}],
        )
        content = response.choices[0].message.content
        if content is None:
            logger.warning(
                "LLM returned None content during HyDE (possible safety filter); "
                "falling back to original query."
            )
            return query
        stripped = content.strip()
        return stripped if stripped else query
    except Exception:
        return query


class RagSearcher:
    """Tri-mode retrieval pipeline supporting simple, advanced, and custom search strategies.

    Three modes are available via the *mode* parameter of :meth:`search`:

    * **simple** — Fast path.  Embeds the raw query, runs L1 dense and sparse
      retrieval concurrently, merges with Reciprocal Rank Fusion (L2), and
      returns the top *k* results immediately (no cross-encoder reranking).
    * **advanced** — Full pipeline.  First generates a HyDE hypothetical
      document to improve dense-search quality, then runs the L1 concurrent
      retrieval and L2 RRF merge, and finally applies L3 cross-encoder
      reranking before returning results.
    * **custom** — Config-driven pipeline.  Reads ``USE_HYDE``, ``USE_SPARSE``,
      and ``USE_RERANKER`` from the injected :class:`~advanced_rag.config.RagConfig`
      to dynamically enable or disable each pipeline stage at runtime.

    Attributes:
        _vector_store: Vector store used for L1 dense and sparse retrieval.
        _embedder: Embedder used to vectorise query or HyDE strings.
        _reranker: Cross-encoder reranker for the L3 pass (advanced mode only).
        _config: Application configuration.
        _llm_router: Shared LiteLLM Router for LLM calls, or ``None`` when
            falling back to direct ``litellm.completion()`` calls.

    Example:
        >>> searcher = RagSearcher(store, embedder, reranker, config)
        >>> results = await searcher.search("What is RAG?", mode="simple")
        >>> results = await searcher.search("What is RAG?", mode="advanced")
    """

    def __init__(
        self,
        vector_store: BaseVectorStore,
        embedder: LiteLLMEmbedder,
        reranker: CrossEncoderReranker,
        config: RagConfig,
        llm_router: Router | None = None,
    ) -> None:
        """Initialise the searcher with its dependency components.

        Args:
            vector_store: Concrete :class:`~advanced_rag.retrieval.vector_store.BaseVectorStore`
                implementation used for L1 retrieval (dense and sparse).
            embedder: :class:`~advanced_rag.ingestion.embedder.LiteLLMEmbedder` for
                vectorising queries or HyDE documents.
            reranker: :class:`~advanced_rag.retrieval.reranker.CrossEncoderReranker` for
                the L3 reranking pass (used in advanced mode only).
            config: :class:`~advanced_rag.config.RagConfig` controlling retrieval limits
                and LLM provider.
            llm_router: Optional shared :class:`~litellm.Router` for LLM completion
                calls.  When provided, HyDE and MQE expansions route through the
                Router so that rate-limited keys are automatically rotated.
        """
        self._vector_store = vector_store
        self._embedder = embedder
        self._reranker = reranker
        self._config = config
        self._llm_router = llm_router

    async def search(
        self,
        query: str,
        mode: Literal["simple", "advanced", "custom"] = "advanced",
        top_k: int | None = None,
    ) -> list[SearchResult]:
        """Run the retrieval pipeline for *query* in the specified *mode*.

        Args:
            query: The raw user query string.
            mode: ``"simple"`` runs L1 dense + sparse search and L2 RRF only,
                returning immediately without cross-encoder reranking.
                ``"advanced"`` additionally generates a HyDE hypothetical
                document for the dense embedding and applies L3 cross-encoder
                reranking on the merged results.
                ``"custom"`` dynamically constructs the pipeline by reading
                ``USE_HYDE``, ``USE_SPARSE``, and ``USE_RERANKER`` from the
                injected config.
            top_k: Number of results to return.  Defaults to
                ``config.L3_FINAL_CONTEXT_LIMIT`` when not provided.

        Returns:
            Ordered list of :class:`~advanced_rag.retrieval.vector_store.SearchResult`
            (highest relevance first), length ≤ *top_k*.
        """
        final_k = top_k if top_k is not None else self._config.L3_FINAL_CONTEXT_LIMIT
        limit = self._config.L1_RETRIEVAL_LIMIT

        if mode == "simple":
            # L1 — embed the raw query for dense search
            query_embedding = self._embedder.embed([query])[0]
            dense_results, sparse_results = await asyncio.gather(
                asyncio.to_thread(self._vector_store.search, query_embedding, limit),
                asyncio.to_thread(self._vector_store.sparse_search, query, limit),
            )
            # L2 — RRF merge; no L3 cross-encoder in simple mode
            merged = compute_rrf(dense_results, sparse_results)
            return merged[:final_k]

        if mode == "custom":
            return await self._search_custom(query, final_k, limit)

        # advanced mode -------------------------------------------------------
        # MQE — generate query variants to broaden recall surface
        queries = await asyncio.to_thread(
            expand_query_mqe, query, self._config, router=self._llm_router
        )

        # L1 — HyDE + dense + sparse for every variant, all concurrently
        per_query = await asyncio.gather(
            *[
                self._retrieve_for_query(q, limit, force_hyde=True, force_sparse=True)
                for q in queries
            ]
        )

        # L2 — N-way RRF merge across all variant result lists
        ranked_lists = [lst for query_lists in per_query for lst in query_lists]
        merged = compute_rrf(*ranked_lists)

        # L3 — cross-encoder reranking offloaded to a thread (CPU-bound)
        return await asyncio.to_thread(self._reranker.rerank, query, merged, final_k)

    async def _retrieve_for_query(
        self,
        query: str,
        limit: int,
        *,
        force_hyde: bool | None = None,
        force_sparse: bool | None = None,
    ) -> list[list[SearchResult]]:
        """Run L1 retrieval for a single query and return its ranked lists.

        ``force_hyde`` and ``force_sparse`` let callers override the config
        flags — useful when ``advanced`` mode needs to lock both on regardless
        of what ``USE_HYDE`` / ``USE_SPARSE`` are set to in custom mode.
        Passing ``None`` (the default) falls back to the config value.

        Args:
            query: A query string (original or MQE variant).
            limit: Maximum number of L1 candidates per retrieval call.
            force_hyde: Override for HyDE; ``None`` reads ``USE_HYDE`` from config.
            force_sparse: Override for sparse leg; ``None`` reads ``USE_SPARSE`` from config.

        Returns:
            A list of one or two ranked :class:`~advanced_rag.retrieval.vector_store.SearchResult`
            lists: ``[dense]`` or ``[dense, sparse]``.
        """
        use_hyde = force_hyde if force_hyde is not None else self._config.USE_HYDE
        use_sparse = force_sparse if force_sparse is not None else self._config.USE_SPARSE

        if use_hyde:
            hyde_doc = await asyncio.to_thread(
                expand_query_hyde, query, self._config, router=self._llm_router
            )
            query_embedding = self._embedder.embed([hyde_doc])[0]
        else:
            query_embedding = self._embedder.embed([query])[0]

        if use_sparse:
            dense, sparse = await asyncio.gather(
                asyncio.to_thread(self._vector_store.search, query_embedding, limit),
                asyncio.to_thread(self._vector_store.sparse_search, query, limit),
            )
            return [dense, sparse]

        dense = await asyncio.to_thread(self._vector_store.search, query_embedding, limit)
        return [dense]

    async def _search_custom(
        self,
        query: str,
        final_k: int,
        limit: int,
    ) -> list[SearchResult]:
        """Execute the config-driven custom pipeline.

        Reads ``USE_MQE``, ``USE_HYDE``, ``USE_SPARSE``, and ``USE_RERANKER``
        from the injected config to dynamically enable or disable each stage.

        When ``USE_MQE`` is enabled, N query variants are generated and their
        retrieval results are merged together via an N-way RRF pass, running
        all variant retrievals concurrently.  ``USE_HYDE`` is applied
        independently to each variant's dense embedding.

        Args:
            query: The raw user query string.
            final_k: Maximum number of results to return.
            limit: L1 candidate retrieval cap.

        Returns:
            Ordered list of :class:`~advanced_rag.retrieval.vector_store.SearchResult`.
        """
        # Stage 1: query expansion — MQE generates N variants; otherwise use original
        if self._config.USE_MQE:
            queries = await asyncio.to_thread(
                expand_query_mqe, query, self._config, router=self._llm_router
            )
        else:
            queries = [query]

        # Stage 2: concurrent L1 retrieval for all queries
        per_query = await asyncio.gather(
            *[self._retrieve_for_query(q, limit) for q in queries]
        )

        # Flatten: [[dense_q1, sparse_q1], [dense_q2, sparse_q2], ...] → flat list
        ranked_lists: list[list[SearchResult]] = [
            lst for query_lists in per_query for lst in query_lists
        ]

        # Stage 3: N-way L2 RRF merge
        merged = compute_rrf(*ranked_lists)

        # Stage 4: optionally apply L3 cross-encoder reranking
        if self._config.USE_RERANKER:
            return self._reranker.rerank(query, merged, top_k=final_k)
        return merged[:final_k]
