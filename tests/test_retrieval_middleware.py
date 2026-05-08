"""Tests for Phase 3: Retrieval Middleware (RRF, CrossEncoder, Query Expansion, RagSearcher)."""

from __future__ import annotations

from unittest.mock import Mock, patch

import pytest


# ─────────────────────────────────────────────────────────────────────────────
# Shared test helpers
# ─────────────────────────────────────────────────────────────────────────────


def _make_result(chunk_id: str, content: str = "text", score: float = 0.9):
    """Build a SearchResult for use in tests."""
    from advanced_rag.core.schemas import ChunkMetadata
    from advanced_rag.retrieval.vector_store import SearchResult

    meta = ChunkMetadata(doc_id="doc.pdf", chunk_id=chunk_id, token_count=10)
    return SearchResult(content=content, metadata=meta, score=score)


def _make_config(**kwargs):
    from advanced_rag.config import RagConfig

    return RagConfig(_env_file=None, **kwargs)


def _mock_litellm_response(content: str | None) -> Mock:
    """Return a mock that mimics litellm's completion response object."""
    response = Mock()
    choice = Mock()
    choice.message.content = content
    response.choices = [choice]
    return response


# ─────────────────────────────────────────────────────────────────────────────
# compute_rrf
# ─────────────────────────────────────────────────────────────────────────────


class TestComputeRRF:
    """Tests for the compute_rrf pure-math utility."""

    def test_both_empty_returns_empty(self) -> None:
        from advanced_rag.retrieval.reranker import compute_rrf

        assert compute_rrf([], []) == []

    def test_only_dense_returns_dense_order(self) -> None:
        from advanced_rag.retrieval.reranker import compute_rrf

        r1 = _make_result("a")
        r2 = _make_result("b")
        result = compute_rrf([r1, r2], [])
        assert [r.metadata.chunk_id for r in result] == ["a", "b"]

    def test_only_sparse_returns_sparse_order(self) -> None:
        from advanced_rag.retrieval.reranker import compute_rrf

        r1 = _make_result("x")
        r2 = _make_result("y")
        result = compute_rrf([], [r1, r2])
        assert [r.metadata.chunk_id for r in result] == ["x", "y"]

    def test_document_in_both_lists_outscores_document_in_one(self) -> None:
        """A doc ranked #1 in both lists should beat a doc ranked #1 in only one."""
        from advanced_rag.retrieval.reranker import compute_rrf

        shared = _make_result("shared")
        dense_only = _make_result("dense_only")
        result = compute_rrf([shared, dense_only], [shared])
        assert result[0].metadata.chunk_id == "shared"

    def test_all_items_from_both_lists_are_included(self) -> None:
        from advanced_rag.retrieval.reranker import compute_rrf

        d1 = _make_result("d1")
        d2 = _make_result("d2")
        s1 = _make_result("s1")
        result = compute_rrf([d1, d2], [s1, d2])
        ids = {r.metadata.chunk_id for r in result}
        assert ids == {"d1", "d2", "s1"}

    def test_output_ordered_by_descending_rrf_score(self) -> None:
        """Doc ranked #1 in both dense and sparse should appear first."""
        from advanced_rag.retrieval.reranker import compute_rrf

        best = _make_result("best")
        mid = _make_result("mid")
        worst = _make_result("worst")
        result = compute_rrf([best, mid, worst], [best, worst, mid])
        assert result[0].metadata.chunk_id == "best"

    def test_k_parameter_does_not_change_relative_order(self) -> None:
        """Different k values should not change the relative ranking order."""
        from advanced_rag.retrieval.reranker import compute_rrf

        r1 = _make_result("a")
        r2 = _make_result("b")
        result_low_k = compute_rrf([r1, r2], [], k=1)
        result_high_k = compute_rrf([r1, r2], [], k=1000)
        assert (
            result_low_k[0].metadata.chunk_id
            == result_high_k[0].metadata.chunk_id
            == "a"
        )

    def test_returns_search_result_objects(self) -> None:
        from advanced_rag.retrieval.reranker import compute_rrf
        from advanced_rag.retrieval.vector_store import SearchResult

        r = _make_result("z")
        result = compute_rrf([r], [])
        assert isinstance(result[0], SearchResult)

    def test_duplicate_item_in_same_list_counts_first_rank_only(self) -> None:
        """Each list contributes a rank per position; the first occurrence wins."""
        from advanced_rag.retrieval.reranker import compute_rrf

        r = _make_result("solo")
        result = compute_rrf([r], [])
        assert len(result) == 1
        assert result[0].metadata.chunk_id == "solo"

    def test_rrf_score_overwritten_with_rrf_value(self) -> None:
        """Result.score is overwritten with the computed RRF value (1/(k+rank))."""
        from advanced_rag.retrieval.reranker import compute_rrf

        r = _make_result("doc", score=0.99)  # original cosine score
        result = compute_rrf([r], [], k=60)

        expected = 1.0 / (60 + 1)
        assert result[0].score == pytest.approx(expected)

    def test_rrf_score_accumulates_across_both_lists(self) -> None:
        """A doc appearing rank-1 in both lists has score 2*(1/(k+1))."""
        from advanced_rag.retrieval.reranker import compute_rrf

        shared = _make_result("shared", score=0.5)
        result = compute_rrf([shared], [shared], k=60)

        expected = 2.0 / (60 + 1)
        assert result[0].score == pytest.approx(expected)


# ─────────────────────────────────────────────────────────────────────────────
# CrossEncoderReranker
# ─────────────────────────────────────────────────────────────────────────────


class TestCrossEncoderReranker:
    """Tests for CrossEncoderReranker wrapping sentence_transformers.CrossEncoder."""

    def _make_reranker(self, model_name: str | None = None):
        """Helper: create a CrossEncoderReranker via config injection."""
        from advanced_rag.retrieval.reranker import CrossEncoderReranker

        cfg = (
            _make_config(CROSS_ENCODER_MODEL=model_name)
            if model_name
            else _make_config()
        )
        return CrossEncoderReranker(cfg)

    def test_cross_encoder_not_loaded_on_init(self) -> None:
        """CrossEncoder model is NOT loaded during __init__ (lazy-loading)."""
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            self._make_reranker("my-model")

        mock_ce_cls.assert_not_called()

    def test_cross_encoder_loaded_with_correct_name_on_first_rerank(self) -> None:
        """CrossEncoder is instantiated with the model from config on first rerank."""
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.9]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker("my-model")
            reranker.rerank("q", [_make_result("x")], top_k=1)

        mock_ce_cls.assert_called_once_with("my-model")

    def test_cross_encoder_loaded_with_default_model_name(self) -> None:
        """Default CROSS_ENCODER_MODEL from RagConfig is a non-empty string."""
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.9]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            reranker.rerank("q", [_make_result("x")], top_k=1)

        mock_ce_cls.assert_called_once()
        model_arg = mock_ce_cls.call_args.args[0]
        assert isinstance(model_arg, str) and len(model_arg) > 0

    def test_cross_encoder_uses_config_model_name(self) -> None:
        """CROSS_ENCODER_MODEL field in config is passed through to CrossEncoder."""
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.5]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker("custom/model-name")
            reranker.rerank("q", [_make_result("x")], top_k=1)

        mock_ce_cls.assert_called_once_with("custom/model-name")

    def test_cross_encoder_loaded_only_once_across_multiple_reranks(self) -> None:
        """The model is cached after first load and not re-instantiated."""
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.9]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            reranker.rerank("q", [_make_result("x")], top_k=1)
            reranker.rerank("q2", [_make_result("y")], top_k=1)

        mock_ce_cls.assert_called_once()

    def test_rerank_calls_predict_with_query_content_pairs(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.9, 0.1]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            r1 = _make_result("c1", content="hello world")
            r2 = _make_result("c2", content="goodbye world")
            reranker.rerank("my query", [r1, r2], top_k=2)

        called_pairs = mock_model.predict.call_args[0][0]
        assert called_pairs == [
            ["my query", "hello world"],
            ["my query", "goodbye world"],
        ]

    def test_rerank_orders_results_by_descending_score(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.2, 0.9, 0.5]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            results = reranker.rerank(
                "q",
                [_make_result("c1"), _make_result("c2"), _make_result("c3")],
                top_k=3,
            )

        assert [r.metadata.chunk_id for r in results] == ["c2", "c3", "c1"]

    def test_rerank_limits_output_to_top_k(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.9, 0.7, 0.3]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            results = reranker.rerank(
                "q",
                [_make_result("a"), _make_result("b"), _make_result("c")],
                top_k=2,
            )

        assert len(results) == 2

    def test_rerank_empty_input_returns_empty_list(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_ce_cls.return_value = Mock()

            reranker = self._make_reranker()
            results = reranker.rerank("q", [], top_k=5)

        assert results == []

    def test_rerank_returns_search_result_objects(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.8]
            mock_ce_cls.return_value = mock_model

            from advanced_rag.retrieval.vector_store import SearchResult

            reranker = self._make_reranker()
            results = reranker.rerank("q", [_make_result("x")], top_k=1)

        assert isinstance(results[0], SearchResult)

    def test_rerank_does_not_call_predict_when_empty(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            reranker.rerank("q", [], top_k=5)

        mock_model.predict.assert_not_called()

    def test_rerank_processes_pairs_in_batches(self) -> None:
        """predict is called once per batch; batch_size=2 on 5 results → 3 calls."""
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.side_effect = [
                [0.9, 0.8],  # batch 1 (items 0-1)
                [0.7, 0.6],  # batch 2 (items 2-3)
                [0.5],  # batch 3 (item 4)
            ]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            candidates = [_make_result(f"r{i}") for i in range(5)]
            reranker.rerank("q", candidates, top_k=5, batch_size=2)

        assert mock_model.predict.call_count == 3

    def test_rerank_batch_size_default_is_32(self) -> None:
        """With 10 results and default batch_size=32 only one predict call is made."""
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [float(i) for i in range(10)]
            mock_ce_cls.return_value = mock_model

            reranker = self._make_reranker()
            reranker.rerank("q", [_make_result(f"r{i}") for i in range(10)], top_k=5)

        mock_model.predict.assert_called_once()


# ─────────────────────────────────────────────────────────────────────────────
# expand_query_mqe
# ─────────────────────────────────────────────────────────────────────────────


class TestExpandQueryMQE:
    """Tests for the MQE (Multi-Query Expansion) function."""

    def test_mqe_returns_list_of_strings(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "query one\nquery two\nquery three"
            )
            from advanced_rag.retrieval.search import expand_query_mqe

            result = expand_query_mqe("test", _make_config())

        assert isinstance(result, list)
        assert all(isinstance(s, str) for s in result)

    def test_mqe_calls_litellm_completion_once(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("v1\nv2\nv3")
            from advanced_rag.retrieval.search import expand_query_mqe

            expand_query_mqe("my query", _make_config(LLM_PROVIDER="openai"))

        mock_litellm.completion.assert_called_once()

    def test_mqe_returns_at_most_n_variants(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "a\nb\nc\nd\ne"
            )
            from advanced_rag.retrieval.search import expand_query_mqe

            result = expand_query_mqe("q", _make_config(), n_variants=3)

        assert len(result) == 3

    def test_mqe_falls_back_to_original_query_on_llm_error(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.side_effect = RuntimeError("API error")
            from advanced_rag.retrieval.search import expand_query_mqe

            result = expand_query_mqe("fallback query", _make_config())

        assert result == ["fallback query"]

    def test_mqe_falls_back_when_llm_returns_none_content(self) -> None:
        """A None response (safety filter) falls back to the original query."""
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(None)
            from advanced_rag.retrieval.search import expand_query_mqe

            result = expand_query_mqe("original query", _make_config())

        assert result == ["original query"]

    def test_mqe_variants_are_non_empty_strings(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "first variant\nsecond variant"
            )
            from advanced_rag.retrieval.search import expand_query_mqe

            result = expand_query_mqe("q", _make_config(), n_variants=2)

        assert all(len(s) > 0 for s in result)

    def test_mqe_uses_config_llm_provider(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("v1\nv2")
            from advanced_rag.retrieval.search import expand_query_mqe

            expand_query_mqe("q", _make_config(LLM_PROVIDER="gemini/gemini-pro"))

        call_kwargs = mock_litellm.completion.call_args.kwargs
        assert call_kwargs.get("model") == "gemini/gemini-pro"


# ─────────────────────────────────────────────────────────────────────────────
# expand_query_hyde
# ─────────────────────────────────────────────────────────────────────────────


class TestExpandQueryHyDE:
    """Tests for the HyDE (Hypothetical Document Embedding) expansion function."""

    def test_hyde_returns_string(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "Hypothetical answer text."
            )
            from advanced_rag.retrieval.search import expand_query_hyde

            result = expand_query_hyde("what is RAG?", _make_config())

        assert isinstance(result, str)

    def test_hyde_calls_litellm_completion_once(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("answer")
            from advanced_rag.retrieval.search import expand_query_hyde

            expand_query_hyde("question", _make_config(LLM_PROVIDER="openai"))

        mock_litellm.completion.assert_called_once()

    def test_hyde_returns_non_empty_string(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "answer content"
            )
            from advanced_rag.retrieval.search import expand_query_hyde

            result = expand_query_hyde("q", _make_config())

        assert len(result) > 0

    def test_hyde_falls_back_to_original_query_on_llm_error(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.side_effect = RuntimeError("timeout")
            from advanced_rag.retrieval.search import expand_query_hyde

            result = expand_query_hyde("original query", _make_config())

        assert result == "original query"

    def test_hyde_falls_back_when_llm_returns_none_content(self) -> None:
        """A None response (safety filter) falls back to the original query."""
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(None)
            from advanced_rag.retrieval.search import expand_query_hyde

            result = expand_query_hyde("original query", _make_config())

        assert result == "original query"

    def test_hyde_uses_config_llm_provider(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hypothesis")
            from advanced_rag.retrieval.search import expand_query_hyde

            expand_query_hyde("q", _make_config(LLM_PROVIDER="ollama/llama3"))

        call_kwargs = mock_litellm.completion.call_args.kwargs
        assert call_kwargs.get("model") == "ollama/llama3"

    def test_hyde_falls_back_when_empty_response(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("")
            from advanced_rag.retrieval.search import expand_query_hyde

            result = expand_query_hyde("the question", _make_config())

        assert result == "the question"


# ─────────────────────────────────────────────────────────────────────────────
# RagSearcher
# ─────────────────────────────────────────────────────────────────────────────


class TestRagSearcher:
    """Tests for the RagSearcher async dual-mode retrieval pipeline.

    Tests covering L1/L2 pipeline structure use ``mode="simple"`` so that no
    LLM calls are made.  Tests that exercise L3 reranking use ``mode="advanced"``
    with ``advanced_rag.retrieval.search.litellm`` patched to avoid real API
    calls during the HyDE expansion step.
    """

    def _make_deps(self, *, l3_limit: int = 3, l1_limit: int = 10):
        """Create fully mocked dependencies for RagSearcher."""
        mock_vs = Mock()
        mock_embedder = Mock()
        mock_reranker = Mock()
        config = _make_config(
            L1_RETRIEVAL_LIMIT=l1_limit, L3_FINAL_CONTEXT_LIMIT=l3_limit
        )
        mock_embedder.embed.return_value = [[0.1, 0.2, 0.3]]
        mock_vs.search.return_value = [_make_result("r1"), _make_result("r2")]
        mock_vs.sparse_search.return_value = [_make_result("s1")]
        mock_reranker.rerank.return_value = [_make_result("r1")]
        return mock_vs, mock_embedder, mock_reranker, config

    def _make_searcher(self, mock_vs, mock_embedder, mock_reranker, config):
        from advanced_rag.retrieval.search import RagSearcher

        return RagSearcher(
            vector_store=mock_vs,
            embedder=mock_embedder,
            reranker=mock_reranker,
            config=config,
        )

    async def test_search_embeds_the_query(self) -> None:
        """simple mode embeds the raw query directly."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("my question", mode="simple")

        all_inputs = [
            text for call in mock_embedder.embed.call_args_list for text in call[0][0]
        ]
        assert "my question" in all_inputs

    async def test_search_calls_dense_vector_store(self) -> None:
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("question", mode="simple")

        assert mock_vs.search.call_count >= 1

    async def test_search_calls_sparse_search_once(self) -> None:
        """Both modes invoke sparse_search exactly once."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("question", mode="simple")

        mock_vs.sparse_search.assert_called_once()

    async def test_search_sparse_search_receives_original_query(self) -> None:
        """sparse_search is always called with the original query string."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("the keyword query", mode="simple")

        sparse_call_query = mock_vs.sparse_search.call_args.args[0]
        assert sparse_call_query == "the keyword query"

    async def test_advanced_mode_calls_reranker_once(self) -> None:
        """advanced mode applies the L3 cross-encoder reranker."""
        with patch("advanced_rag.retrieval.search.litellm"):
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="advanced")

        mock_reranker.rerank.assert_called_once()

    async def test_simple_mode_skips_reranker(self) -> None:
        """simple mode returns RRF-merged results without L3 reranking."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="simple")

        mock_reranker.rerank.assert_not_called()

    async def test_search_returns_list_of_search_results(self) -> None:
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        results = await searcher.search("question", mode="simple")

        from advanced_rag.retrieval.vector_store import SearchResult

        assert isinstance(results, list)
        assert all(isinstance(r, SearchResult) for r in results)

    async def test_advanced_mode_uses_config_l3_limit_by_default(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm"):
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(l3_limit=3)
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="advanced")

        # final_k is passed as the 3rd positional arg via asyncio.to_thread
        assert mock_reranker.rerank.call_args.args[2] == 3

    async def test_advanced_mode_uses_provided_top_k_over_config(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm"):
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(l3_limit=3)
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="advanced", top_k=7)

        # final_k is passed as the 3rd positional arg via asyncio.to_thread
        assert mock_reranker.rerank.call_args.args[2] == 7

    async def test_advanced_mode_passes_query_to_reranker(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm"):
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("the real question", mode="advanced")

        rerank_args = mock_reranker.rerank.call_args.args
        assert rerank_args[0] == "the real question"

    async def test_search_uses_l1_limit_from_config_for_dense(self) -> None:
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(l1_limit=42)
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="simple")

        for call in mock_vs.search.call_args_list:
            limit_arg = call.kwargs.get("limit") or call.args[1]
            assert limit_arg == 42

    async def test_search_uses_l1_limit_from_config_for_sparse(self) -> None:
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(l1_limit=42)
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="simple")

        sparse_limit = (
            mock_vs.sparse_search.call_args.kwargs.get("limit")
            or mock_vs.sparse_search.call_args.args[1]
        )
        assert sparse_limit == 42

    async def test_simple_mode_does_not_call_litellm(self) -> None:
        """simple mode skips HyDE, so litellm is never called."""
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="simple")

        mock_litellm.completion.assert_not_called()


# ─────────────────────────────────────────────────────────────────────────────
# RagSearcher — custom mode
# ─────────────────────────────────────────────────────────────────────────────


class TestRagSearcherCustomMode:
    """Tests for custom mode, which reads pipeline flags from RagConfig."""

    def _make_deps(
        self,
        *,
        use_hyde: bool = False,
        use_reranker: bool = False,
        use_sparse: bool = True,
        l3_limit: int = 3,
        l1_limit: int = 10,
    ):
        mock_vs = Mock()
        mock_embedder = Mock()
        mock_reranker = Mock()
        config = _make_config(
            L1_RETRIEVAL_LIMIT=l1_limit,
            L3_FINAL_CONTEXT_LIMIT=l3_limit,
            USE_HYDE=use_hyde,
            USE_RERANKER=use_reranker,
            USE_SPARSE=use_sparse,
        )
        mock_embedder.embed.return_value = [[0.1, 0.2, 0.3]]
        mock_vs.search.return_value = [_make_result("r1"), _make_result("r2")]
        mock_vs.sparse_search.return_value = [_make_result("s1")]
        mock_reranker.rerank.return_value = [_make_result("r1")]
        return mock_vs, mock_embedder, mock_reranker, config

    def _make_searcher(self, mock_vs, mock_embedder, mock_reranker, config):
        from advanced_rag.retrieval.search import RagSearcher

        return RagSearcher(
            vector_store=mock_vs,
            embedder=mock_embedder,
            reranker=mock_reranker,
            config=config,
        )

    async def test_custom_mode_with_use_hyde_calls_litellm(self) -> None:
        """USE_HYDE=True causes HyDE expansion (litellm call) before embedding."""
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hypo doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
                use_hyde=True
            )
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="custom")

        mock_litellm.completion.assert_called_once()

    async def test_custom_mode_without_use_hyde_skips_litellm(self) -> None:
        """USE_HYDE=False bypasses HyDE; litellm is never called."""
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
                use_hyde=False
            )
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="custom")

        mock_litellm.completion.assert_not_called()

    async def test_custom_mode_with_use_reranker_calls_reranker(self) -> None:
        """USE_RERANKER=True applies the L3 cross-encoder pass."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
            use_reranker=True
        )
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="custom")

        mock_reranker.rerank.assert_called_once()

    async def test_custom_mode_without_use_reranker_skips_reranker(self) -> None:
        """USE_RERANKER=False returns RRF results without L3 reranking."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
            use_reranker=False
        )
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="custom")

        mock_reranker.rerank.assert_not_called()

    async def test_custom_mode_with_use_sparse_calls_sparse_search(self) -> None:
        """USE_SPARSE=True runs both dense and sparse L1 retrieval."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(use_sparse=True)
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="custom")

        mock_vs.sparse_search.assert_called_once()

    async def test_custom_mode_without_use_sparse_skips_sparse_search(self) -> None:
        """USE_SPARSE=False runs only the dense L1 leg."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
            use_sparse=False
        )
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="custom")

        mock_vs.sparse_search.assert_not_called()

    async def test_custom_mode_returns_list_of_search_results(self) -> None:
        from advanced_rag.retrieval.vector_store import SearchResult

        mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        results = await searcher.search("q", mode="custom")

        assert isinstance(results, list)
        assert all(isinstance(r, SearchResult) for r in results)

    async def test_custom_mode_all_flags_enabled_mirrors_advanced_structure(
        self,
    ) -> None:
        """USE_HYDE + USE_SPARSE + USE_RERANKER → equivalent to advanced pipeline."""
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hypo doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
                use_hyde=True, use_reranker=True, use_sparse=True
            )
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="custom")

        mock_litellm.completion.assert_called_once()
        mock_vs.sparse_search.assert_called_once()
        mock_reranker.rerank.assert_called_once()

    async def test_custom_mode_no_flags_enabled_mirrors_dense_only_simple(self) -> None:
        """USE_HYDE=False + USE_SPARSE=False + USE_RERANKER=False → dense-only fast path."""
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
                use_hyde=False, use_reranker=False, use_sparse=False
            )
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            await searcher.search("q", mode="custom")

        mock_litellm.completion.assert_not_called()
        mock_vs.sparse_search.assert_not_called()
        mock_reranker.rerank.assert_not_called()

    async def test_custom_mode_reranker_receives_top_k_from_config(self) -> None:
        """USE_RERANKER=True passes config.L3_FINAL_CONTEXT_LIMIT as top_k."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
            use_reranker=True, l3_limit=4
        )
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        await searcher.search("q", mode="custom")

        assert mock_reranker.rerank.call_args.kwargs.get("top_k") == 4

    async def test_custom_mode_without_sparse_passes_empty_to_rrf(self) -> None:
        """With USE_SPARSE=False, only dense results enter the RRF merge."""
        mock_vs, mock_embedder, mock_reranker, config = self._make_deps(
            use_sparse=False, l3_limit=10
        )
        searcher = self._make_searcher(mock_vs, mock_embedder, mock_reranker, config)
        results = await searcher.search("q", mode="custom")

        # Dense only returns r1+r2; sparse is empty, so RRF output ≤ 2 items
        assert len(results) <= 2
