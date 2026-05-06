"""Tests for Phase 4: LangGraph nodes, edges, and graph compilation."""

from __future__ import annotations

from unittest.mock import Mock, patch



# ─── Helpers ─────────────────────────────────────────────────────────────────


def _make_config(**kwargs):
    from advanced_rag.config import RagConfig

    return RagConfig(_env_file=None, **kwargs)


def _make_agent_state(**overrides) -> dict:
    """Return a fully-populated AgentState dict for use in tests."""
    base = {
        "question": "What is retrieval-augmented generation?",
        "documents": [],
        "web_fallback": False,
        "generation": "",
        "retries": 0,
    }
    base.update(overrides)
    return base


def _mock_litellm_response(content: str) -> Mock:
    """Return a mock mimicking a litellm completion response."""
    response = Mock()
    choice = Mock()
    choice.message.content = content
    response.choices = [choice]
    return response


def _make_search_result(chunk_id: str = "c1", content: str = "chunk text") -> object:
    from advanced_rag.core.schemas import ChunkMetadata
    from advanced_rag.retrieval.vector_store import SearchResult

    meta = ChunkMetadata(doc_id="doc.pdf", chunk_id=chunk_id, token_count=10)
    return SearchResult(content=content, metadata=meta, score=0.9)


def _make_document(content: str = "doc content", **meta_kwargs):
    from langchain_core.documents import Document

    return Document(
        page_content=content, metadata={"doc_id": "d1", "chunk_id": "c1", **meta_kwargs}
    )


# ─── make_retrieve_node ───────────────────────────────────────────────────────


class TestMakeRetrieveNode:
    """Tests for the retrieve_node factory."""

    def test_retrieve_node_calls_searcher_with_question(self) -> None:
        from advanced_rag.graph.nodes import make_retrieve_node

        mock_searcher = Mock()
        mock_searcher.search.return_value = []

        node = make_retrieve_node(mock_searcher)
        node(_make_agent_state(question="my exact question"))

        mock_searcher.search.assert_called_once_with("my exact question")

    def test_retrieve_node_returns_documents_key(self) -> None:
        from advanced_rag.graph.nodes import make_retrieve_node

        mock_searcher = Mock()
        mock_searcher.search.return_value = [_make_search_result()]

        node = make_retrieve_node(mock_searcher)
        update = node(_make_agent_state())

        assert "documents" in update

    def test_retrieve_node_converts_search_results_to_documents(self) -> None:
        from advanced_rag.graph.nodes import make_retrieve_node
        from langchain_core.documents import Document

        mock_searcher = Mock()
        mock_searcher.search.return_value = [_make_search_result(content="hello world")]

        node = make_retrieve_node(mock_searcher)
        update = node(_make_agent_state())

        assert len(update["documents"]) == 1
        assert isinstance(update["documents"][0], Document)

    def test_retrieve_node_document_page_content_matches_result_content(self) -> None:
        from advanced_rag.graph.nodes import make_retrieve_node

        mock_searcher = Mock()
        mock_searcher.search.return_value = [
            _make_search_result(content="unique content abc")
        ]

        node = make_retrieve_node(mock_searcher)
        update = node(_make_agent_state())

        assert update["documents"][0].page_content == "unique content abc"

    def test_retrieve_node_document_metadata_contains_doc_id(self) -> None:
        from advanced_rag.graph.nodes import make_retrieve_node

        mock_searcher = Mock()
        mock_searcher.search.return_value = [_make_search_result(chunk_id="chunk-abc")]

        node = make_retrieve_node(mock_searcher)
        update = node(_make_agent_state())

        assert "chunk_id" in update["documents"][0].metadata
        assert update["documents"][0].metadata["chunk_id"] == "chunk-abc"

    def test_retrieve_node_returns_empty_list_when_no_results(self) -> None:
        from advanced_rag.graph.nodes import make_retrieve_node

        mock_searcher = Mock()
        mock_searcher.search.return_value = []

        node = make_retrieve_node(mock_searcher)
        update = node(_make_agent_state())

        assert update["documents"] == []

    def test_retrieve_node_preserves_multiple_results(self) -> None:
        from advanced_rag.graph.nodes import make_retrieve_node

        mock_searcher = Mock()
        mock_searcher.search.return_value = [
            _make_search_result("c1"),
            _make_search_result("c2"),
            _make_search_result("c3"),
        ]

        node = make_retrieve_node(mock_searcher)
        update = node(_make_agent_state())

        assert len(update["documents"]) == 3


# ─── make_grade_documents_node ────────────────────────────────────────────────


class TestMakeGradeDocumentsNode:
    """Tests for the grade_documents_node factory."""

    def test_grade_all_relevant_sets_web_fallback_false(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("yes")

            node = make_grade_documents_node(_make_config())
            update = node(_make_agent_state(documents=[_make_document()]))

        assert update["web_fallback"] is False

    def test_grade_no_relevant_sets_web_fallback_true(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("no")

            node = make_grade_documents_node(_make_config())
            update = node(_make_agent_state(documents=[_make_document()]))

        assert update["web_fallback"] is True

    def test_grade_calls_litellm_once_per_document(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("yes")

            node = make_grade_documents_node(_make_config())
            docs = [_make_document(content=f"doc {i}") for i in range(3)]
            node(_make_agent_state(documents=docs))

        assert mock_litellm.completion.call_count == 3

    def test_grade_filters_out_irrelevant_documents(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        grades = ["yes", "no", "yes"]
        idx = [0]

        def side_effect(*args, **kwargs):
            resp = _mock_litellm_response(grades[idx[0]])
            idx[0] += 1
            return resp

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.side_effect = side_effect

            node = make_grade_documents_node(_make_config())
            docs = [_make_document(content=f"doc {i}") for i in range(3)]
            update = node(_make_agent_state(documents=docs))

        assert len(update["documents"]) == 2

    def test_grade_empty_docs_sets_web_fallback_true_without_llm_call(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            node = make_grade_documents_node(_make_config())
            update = node(_make_agent_state(documents=[]))

        assert update["web_fallback"] is True
        mock_litellm.completion.assert_not_called()

    def test_grade_uses_config_llm_provider_for_grading(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("yes")

            node = make_grade_documents_node(
                _make_config(LLM_PROVIDER="gemini/gemini-pro")
            )
            node(_make_agent_state(documents=[_make_document()]))

        call_kwargs = mock_litellm.completion.call_args.kwargs
        assert call_kwargs.get("model") == "gemini/gemini-pro"

    def test_grade_question_appears_in_grading_prompt(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("yes")

            node = make_grade_documents_node(_make_config())
            node(
                _make_agent_state(
                    question="unique question xyz", documents=[_make_document()]
                )
            )

        messages = mock_litellm.completion.call_args.kwargs.get("messages", [])
        all_content = " ".join(str(m.get("content", "")) for m in messages)
        assert "unique question xyz" in all_content

    def test_grade_returns_documents_key(self) -> None:
        from advanced_rag.graph.nodes import make_grade_documents_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("yes")

            node = make_grade_documents_node(_make_config())
            update = node(_make_agent_state(documents=[_make_document()]))

        assert "documents" in update


# ─── make_web_search_node ─────────────────────────────────────────────────────


class TestMakeWebSearchNode:
    """Tests for the web_search_node factory."""

    def test_web_search_calls_provider_with_question(self) -> None:
        from advanced_rag.graph.nodes import make_web_search_node

        mock_provider = Mock()
        mock_provider.search.return_value = []

        node = make_web_search_node(mock_provider)
        node(_make_agent_state(question="what is CRAG?"))

        mock_provider.search.assert_called_once_with("what is CRAG?")

    def test_web_search_returns_documents_key(self) -> None:
        from advanced_rag.graph.nodes import make_web_search_node

        mock_provider = Mock()
        mock_provider.search.return_value = [_make_document("web result")]

        node = make_web_search_node(mock_provider)
        update = node(_make_agent_state())

        assert "documents" in update

    def test_web_search_returns_provider_documents(self) -> None:
        from advanced_rag.graph.nodes import make_web_search_node
        from langchain_core.documents import Document

        web_doc = Document(
            page_content="**Title**\nBody text.\n[Source](https://x.com)"
        )
        mock_provider = Mock()
        mock_provider.search.return_value = [web_doc]

        node = make_web_search_node(mock_provider)
        update = node(_make_agent_state())

        assert update["documents"] == [web_doc]

    def test_web_search_replaces_existing_documents(self) -> None:
        from advanced_rag.graph.nodes import make_web_search_node
        from langchain_core.documents import Document

        web_doc = Document(page_content="fresh web content")
        mock_provider = Mock()
        mock_provider.search.return_value = [web_doc]

        node = make_web_search_node(mock_provider)
        old_doc = _make_document("old retrieved content")
        update = node(_make_agent_state(documents=[old_doc]))

        # Web search replaces, not appends
        assert len(update["documents"]) == 1
        assert update["documents"][0].page_content == "fresh web content"

    def test_web_search_returns_empty_when_provider_returns_empty(self) -> None:
        from advanced_rag.graph.nodes import make_web_search_node

        mock_provider = Mock()
        mock_provider.search.return_value = []

        node = make_web_search_node(mock_provider)
        update = node(_make_agent_state())

        assert update["documents"] == []


# ─── make_generate_node ───────────────────────────────────────────────────────


class TestMakeGenerateNode:
    """Tests for the generate_node factory."""

    def test_generate_calls_litellm_completion(self) -> None:
        from advanced_rag.graph.nodes import make_generate_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("answer")

            node = make_generate_node(_make_config())
            node(_make_agent_state(documents=[_make_document()]))

        mock_litellm.completion.assert_called_once()

    def test_generate_returns_generation_key(self) -> None:
        from advanced_rag.graph.nodes import make_generate_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "final answer"
            )

            node = make_generate_node(_make_config())
            update = node(_make_agent_state(documents=[_make_document()]))

        assert "generation" in update

    def test_generate_returns_llm_response_content(self) -> None:
        from advanced_rag.graph.nodes import make_generate_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "The answer is 42."
            )

            node = make_generate_node(_make_config())
            update = node(_make_agent_state(documents=[_make_document()]))

        assert update["generation"] == "The answer is 42."

    def test_generate_includes_document_content_in_prompt(self) -> None:
        from advanced_rag.graph.nodes import make_generate_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("answer")

            node = make_generate_node(_make_config())
            doc = _make_document("unique_content_marker_xyz")
            node(_make_agent_state(documents=[doc]))

        messages = mock_litellm.completion.call_args.kwargs.get("messages", [])
        all_content = " ".join(str(m.get("content", "")) for m in messages)
        assert "unique_content_marker_xyz" in all_content

    def test_generate_includes_question_in_prompt(self) -> None:
        from advanced_rag.graph.nodes import make_generate_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("answer")

            node = make_generate_node(_make_config())
            node(
                _make_agent_state(
                    question="unique_question_marker_abc", documents=[_make_document()]
                )
            )

        messages = mock_litellm.completion.call_args.kwargs.get("messages", [])
        all_content = " ".join(str(m.get("content", "")) for m in messages)
        assert "unique_question_marker_abc" in all_content

    def test_generate_uses_config_llm_provider(self) -> None:
        from advanced_rag.graph.nodes import make_generate_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response("answer")

            node = make_generate_node(_make_config(LLM_PROVIDER="ollama/llama3"))
            node(_make_agent_state(documents=[_make_document()]))

        call_kwargs = mock_litellm.completion.call_args.kwargs
        assert call_kwargs.get("model") == "ollama/llama3"

    def test_generate_strips_whitespace_from_response(self) -> None:
        from advanced_rag.graph.nodes import make_generate_node

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.return_value = _mock_litellm_response(
                "  answer text  \n"
            )

            node = make_generate_node(_make_config())
            update = node(_make_agent_state(documents=[_make_document()]))

        assert update["generation"] == "answer text"


# ─── route_after_grading ──────────────────────────────────────────────────────


class TestRouteAfterGrading:
    """Tests for the conditional edge routing function."""

    def test_routes_to_web_search_when_web_fallback_is_true(self) -> None:
        from advanced_rag.graph.edges import route_after_grading

        result = route_after_grading(_make_agent_state(web_fallback=True))

        assert result == "web_search_node"

    def test_routes_to_generate_when_web_fallback_is_false(self) -> None:
        from advanced_rag.graph.edges import route_after_grading

        result = route_after_grading(
            _make_agent_state(documents=[_make_document()], web_fallback=False)
        )

        assert result == "generate_node"

    def test_returns_string(self) -> None:
        from advanced_rag.graph.edges import route_after_grading

        result = route_after_grading(_make_agent_state(web_fallback=False))

        assert isinstance(result, str)

    def test_routes_to_web_search_when_documents_empty_and_web_fallback_true(
        self,
    ) -> None:
        from advanced_rag.graph.edges import route_after_grading

        result = route_after_grading(_make_agent_state(documents=[], web_fallback=True))

        assert result == "web_search_node"


# ─── build_rag_graph ──────────────────────────────────────────────────────────


class TestBuildRagGraph:
    """Tests for the graph compilation function."""

    def test_build_returns_non_none_object(self) -> None:
        from advanced_rag.graph.builder import build_rag_graph
        from advanced_rag.tools.web_search import NoSearch

        graph = build_rag_graph(
            searcher=Mock(), config=_make_config(), web_provider=NoSearch()
        )

        assert graph is not None

    def test_compiled_graph_has_invoke_method(self) -> None:
        from advanced_rag.graph.builder import build_rag_graph
        from advanced_rag.tools.web_search import NoSearch

        graph = build_rag_graph(
            searcher=Mock(), config=_make_config(), web_provider=NoSearch()
        )

        assert hasattr(graph, "invoke")

    def test_compiled_graph_has_stream_method(self) -> None:
        from advanced_rag.graph.builder import build_rag_graph
        from advanced_rag.tools.web_search import NoSearch

        graph = build_rag_graph(
            searcher=Mock(), config=_make_config(), web_provider=NoSearch()
        )

        assert hasattr(graph, "stream")

    def test_build_uses_default_provider_when_not_provided(self) -> None:
        from advanced_rag.graph.builder import build_rag_graph

        graph = build_rag_graph(
            searcher=Mock(), config=_make_config(WEB_SEARCH_PROVIDER="none")
        )

        assert graph is not None

    def test_graph_invoke_produces_generation_via_direct_path(self) -> None:
        """End-to-end test: relevant docs → grade yes → generate → answer."""
        from advanced_rag.graph.builder import build_rag_graph
        from advanced_rag.tools.web_search import NoSearch

        mock_searcher = Mock()
        mock_searcher.search.return_value = [_make_search_result("c1", "relevant text")]

        grade_response = _mock_litellm_response("yes")
        generate_response = _mock_litellm_response("The final answer.")
        responses = [grade_response, generate_response]
        call_idx = [0]

        def side_effect(*args, **kwargs):
            resp = responses[min(call_idx[0], len(responses) - 1)]
            call_idx[0] += 1
            return resp

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.side_effect = side_effect

            graph = build_rag_graph(
                searcher=mock_searcher,
                config=_make_config(),
                web_provider=NoSearch(),
            )
            result = graph.invoke(
                {
                    "question": "test query",
                    "documents": [],
                    "web_fallback": False,
                    "generation": "",
                    "retries": 0,
                },
                config={"configurable": {"thread_id": "test-thread-1"}},
            )

        assert result["generation"] == "The final answer."

    def test_graph_invoke_triggers_web_search_when_docs_graded_irrelevant(self) -> None:
        """End-to-end test: irrelevant docs → grade no → web search → generate."""
        from advanced_rag.graph.builder import build_rag_graph
        from advanced_rag.tools.web_search import WebSearchProvider
        from langchain_core.documents import Document

        mock_searcher = Mock()
        mock_searcher.search.return_value = [
            _make_search_result("c1", "irrelevant text")
        ]

        web_doc = Document(
            page_content="**Web Result**\nWeb body text.\n[Source](https://example.com)",
            metadata={
                "url": "https://example.com",
                "source": "web_search",
                "doc_id": "https://example.com",
                "chunk_id": "https://example.com",
            },
        )
        mock_provider = Mock(spec=WebSearchProvider)
        mock_provider.search.return_value = [web_doc]

        grade_response = _mock_litellm_response("no")
        generate_response = _mock_litellm_response("Web-sourced answer.")
        responses = [grade_response, generate_response]
        call_idx = [0]

        def side_effect(*args, **kwargs):
            resp = responses[min(call_idx[0], len(responses) - 1)]
            call_idx[0] += 1
            return resp

        with patch("advanced_rag.graph.nodes.litellm") as mock_litellm:
            mock_litellm.completion.side_effect = side_effect

            graph = build_rag_graph(
                searcher=mock_searcher,
                config=_make_config(),
                web_provider=mock_provider,
            )
            result = graph.invoke(
                {
                    "question": "test query",
                    "documents": [],
                    "web_fallback": False,
                    "generation": "",
                    "retries": 0,
                },
                config={"configurable": {"thread_id": "test-thread-2"}},
            )

        mock_provider.search.assert_called_once()
        assert result["generation"] == "Web-sourced answer."
