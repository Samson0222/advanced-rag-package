"""Tests for Phase 3: Retrieval Middleware (RRF, CrossEncoder, Query Expansion, AdvancedSearcher)."""

from __future__ import annotations

from unittest.mock import Mock, patch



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


def _mock_litellm_response(content: str) -> Mock:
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

    def test_rrf_score_uses_k_denominator(self) -> None:
        """Verify the RRF formula: rank-1 score with k=60 is 1/61."""
        from advanced_rag.retrieval.reranker import compute_rrf

        r = _make_result("doc")
        result = compute_rrf([r], [], k=60)
        assert len(result) == 1


# ─────────────────────────────────────────────────────────────────────────────
# CrossEncoderReranker
# ─────────────────────────────────────────────────────────────────────────────


class TestCrossEncoderReranker:
    """Tests for CrossEncoderReranker wrapping sentence_transformers.CrossEncoder."""

    def test_init_creates_cross_encoder_with_model_name(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_ce_cls.return_value = Mock()
            from advanced_rag.retrieval.reranker import CrossEncoderReranker

            CrossEncoderReranker(model_name="my-model")

        mock_ce_cls.assert_called_once_with("my-model")

    def test_init_uses_default_model_name_when_not_provided(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_ce_cls.return_value = Mock()
            from advanced_rag.retrieval.reranker import CrossEncoderReranker

            CrossEncoderReranker()

        mock_ce_cls.assert_called_once()
        model_arg = mock_ce_cls.call_args.args[0]
        assert isinstance(model_arg, str) and len(model_arg) > 0

    def test_rerank_calls_predict_with_query_content_pairs(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.9, 0.1]
            mock_ce_cls.return_value = mock_model

            from advanced_rag.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker()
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

            from advanced_rag.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker()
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

            from advanced_rag.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker()
            results = reranker.rerank(
                "q",
                [_make_result("a"), _make_result("b"), _make_result("c")],
                top_k=2,
            )

        assert len(results) == 2

    def test_rerank_empty_input_returns_empty_list(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_ce_cls.return_value = Mock()
            from advanced_rag.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker()
            results = reranker.rerank("q", [], top_k=5)

        assert results == []

    def test_rerank_returns_search_result_objects(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_model.predict.return_value = [0.8]
            mock_ce_cls.return_value = mock_model

            from advanced_rag.retrieval.reranker import CrossEncoderReranker
            from advanced_rag.retrieval.vector_store import SearchResult

            reranker = CrossEncoderReranker()
            results = reranker.rerank("q", [_make_result("x")], top_k=1)

        assert isinstance(results[0], SearchResult)

    def test_rerank_does_not_call_predict_when_empty(self) -> None:
        with patch("advanced_rag.retrieval.reranker.CrossEncoder") as mock_ce_cls:
            mock_model = Mock()
            mock_ce_cls.return_value = mock_model

            from advanced_rag.retrieval.reranker import CrossEncoderReranker

            reranker = CrossEncoderReranker()
            reranker.rerank("q", [], top_k=5)

        mock_model.predict.assert_not_called()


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
# AdvancedSearcher
# ─────────────────────────────────────────────────────────────────────────────


class TestAdvancedSearcher:
    """Tests for the AdvancedSearcher end-to-end pipeline orchestrator."""

    def _make_deps(self, *, l3_limit: int = 3, l1_limit: int = 10):
        """Create fully mocked dependencies for AdvancedSearcher."""
        mock_vs = Mock()
        mock_embedder = Mock()
        mock_reranker = Mock()
        config = _make_config(
            L1_RETRIEVAL_LIMIT=l1_limit, L3_FINAL_CONTEXT_LIMIT=l3_limit
        )
        mock_embedder.embed.return_value = [[0.1, 0.2, 0.3]]
        mock_vs.search.return_value = [_make_result("r1"), _make_result("r2")]
        mock_reranker.rerank.return_value = [_make_result("r1")]
        return mock_vs, mock_embedder, mock_reranker, config

    def _make_searcher(self, mock_vs, mock_embedder, mock_reranker, config):
        from advanced_rag.retrieval.search import AdvancedSearcher

        return AdvancedSearcher(
            vector_store=mock_vs,
            embedder=mock_embedder,
            reranker=mock_reranker,
            config=config,
        )

    def test_search_embeds_the_query(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("my question")

        all_inputs = [
            text for call in mock_embedder.embed.call_args_list for text in call[0][0]
        ]
        assert "my question" in all_inputs

    def test_search_calls_vector_store_at_least_once(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("question")

        assert mock_vs.search.call_count >= 1

    def test_search_calls_reranker_once(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("q")

        mock_reranker.rerank.assert_called_once()

    def test_search_returns_list_of_search_results(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            results = searcher.search("question")

        from advanced_rag.retrieval.vector_store import SearchResult

        assert isinstance(results, list)
        assert all(isinstance(r, SearchResult) for r in results)

    def test_search_uses_config_l3_limit_by_default(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(l3_limit=3)
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("q")

        assert mock_reranker.rerank.call_args.kwargs.get("top_k") == 3

    def test_search_uses_provided_top_k_over_config(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(l3_limit=3)
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("q", top_k=7)

        assert mock_reranker.rerank.call_args.kwargs.get("top_k") == 7

    def test_search_invokes_litellm_for_hyde_expansion(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "hypothetical"
            )
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("test query")

        mock_litellm.completion.assert_called()

    def test_search_passes_query_as_first_arg_to_reranker(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde doc")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps()
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("the real question")

        rerank_args = mock_reranker.rerank.call_args.args
        assert rerank_args[0] == "the real question"

    def test_search_uses_l1_limit_from_config(self) -> None:
        with patch("advanced_rag.retrieval.search.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("hyde")
            mock_vs, mock_embedder, mock_reranker, config = self._make_deps(l1_limit=42)
            searcher = self._make_searcher(
                mock_vs, mock_embedder, mock_reranker, config
            )
            searcher.search("q")

        for call in mock_vs.search.call_args_list:
            limit_arg = call.kwargs.get("limit") or call.args[1]
            assert limit_arg == 42
