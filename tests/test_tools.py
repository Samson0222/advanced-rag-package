"""Tests for Phase 4: Web search strategy providers."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest


# ─── Helpers ─────────────────────────────────────────────────────────────────


def _make_config(**kwargs):
    from advanced_rag.config import RagConfig

    return RagConfig(_env_file=None, **kwargs)


def _make_ddgs_result(
    title: str = "Test Title",
    href: str = "https://example.com",
    body: str = "Test body text.",
) -> dict:
    return {"title": title, "href": href, "body": body}


def _make_ddgs_mock(results: list[dict]) -> MagicMock:
    """Return a MagicMock that behaves as a DDGS context manager."""
    mock_instance = MagicMock()
    mock_instance.text.return_value = results
    mock_instance.__enter__.return_value = mock_instance
    mock_instance.__exit__.return_value = False
    return mock_instance


# ─── DuckDuckGoSearch ─────────────────────────────────────────────────────────


class TestDuckDuckGoSearch:
    """Tests for the DuckDuckGoSearch provider."""

    def test_search_returns_list_of_documents(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock([_make_ddgs_result()])

            from advanced_rag.tools.web_search import DuckDuckGoSearch
            from langchain_core.documents import Document

            results = DuckDuckGoSearch().search("test query")

        assert isinstance(results, list)
        assert all(isinstance(r, Document) for r in results)

    def test_search_calls_ddgs_text_with_query(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_instance = _make_ddgs_mock([])
            mock_ddgs_cls.return_value = mock_instance

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            DuckDuckGoSearch().search("what is RAG?")

        mock_instance.text.assert_called_once()
        call_kwargs = mock_instance.text.call_args
        # First positional arg or keywords kwarg should contain the query
        first_arg = (
            call_kwargs.args[0]
            if call_kwargs.args
            else call_kwargs.kwargs.get("keywords", "")
        )
        assert "what is RAG?" in first_arg

    def test_search_includes_title_in_page_content(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock(
                [_make_ddgs_result(title="Unique Title XYZ")]
            )

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            results = DuckDuckGoSearch().search("query")

        assert "Unique Title XYZ" in results[0].page_content

    def test_search_includes_body_in_page_content(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock(
                [_make_ddgs_result(body="Important body text abc123")]
            )

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            results = DuckDuckGoSearch().search("query")

        assert "Important body text abc123" in results[0].page_content

    def test_search_stores_url_in_metadata(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock(
                [_make_ddgs_result(href="https://source.example.com")]
            )

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            results = DuckDuckGoSearch().search("query")

        assert results[0].metadata["url"] == "https://source.example.com"

    def test_search_marks_source_as_web_search_in_metadata(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock([_make_ddgs_result()])

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            results = DuckDuckGoSearch().search("query")

        assert results[0].metadata.get("source") == "web_search"

    def test_search_returns_empty_list_when_no_results(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock([])

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            results = DuckDuckGoSearch().search("obscure query with no results")

        assert results == []

    def test_search_returns_one_document_per_result(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock(
                [_make_ddgs_result(title=f"Title {i}") for i in range(3)]
            )

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            results = DuckDuckGoSearch().search("query", max_results=3)

        assert len(results) == 3

    def test_search_stores_title_in_metadata(self) -> None:
        with patch("advanced_rag.tools.web_search.DDGS") as mock_ddgs_cls:
            mock_ddgs_cls.return_value = _make_ddgs_mock(
                [_make_ddgs_result(title="My Page Title")]
            )

            from advanced_rag.tools.web_search import DuckDuckGoSearch

            results = DuckDuckGoSearch().search("query")

        assert results[0].metadata.get("title") == "My Page Title"


# ─── NoSearch ────────────────────────────────────────────────────────────────


class TestNoSearch:
    """Tests for the NoSearch null provider."""

    def test_returns_empty_list(self) -> None:
        from advanced_rag.tools.web_search import NoSearch

        assert NoSearch().search("any query") == []

    def test_returns_list_type(self) -> None:
        from advanced_rag.tools.web_search import NoSearch

        results = NoSearch().search("query")
        assert isinstance(results, list)

    def test_does_not_raise_on_empty_query(self) -> None:
        from advanced_rag.tools.web_search import NoSearch

        results = NoSearch().search("")
        assert results == []


# ─── get_web_search_provider ─────────────────────────────────────────────────


class TestGetWebSearchProvider:
    """Tests for the provider factory function."""

    def test_returns_duckduckgo_for_duckduckgo_config(self) -> None:
        from advanced_rag.tools.web_search import (
            DuckDuckGoSearch,
            get_web_search_provider,
        )

        provider = get_web_search_provider(
            _make_config(WEB_SEARCH_PROVIDER="duckduckgo")
        )

        assert isinstance(provider, DuckDuckGoSearch)

    def test_returns_no_search_for_none_config(self) -> None:
        from advanced_rag.tools.web_search import NoSearch, get_web_search_provider

        provider = get_web_search_provider(_make_config(WEB_SEARCH_PROVIDER="none"))

        assert isinstance(provider, NoSearch)

    def test_raises_configuration_error_for_tavily_without_api_key(self) -> None:
        from advanced_rag.config import RagConfigurationError
        from advanced_rag.tools.web_search import get_web_search_provider

        with pytest.raises(RagConfigurationError, match="TAVILY_API_KEY"):
            get_web_search_provider(
                _make_config(WEB_SEARCH_PROVIDER="tavily", TAVILY_API_KEY=None)
            )

    def test_raises_configuration_error_for_unknown_provider(self) -> None:
        from advanced_rag.config import RagConfigurationError
        from advanced_rag.tools.web_search import get_web_search_provider

        # RagConfig's Literal type prevents "google" at creation time, so we
        # bypass validation to test get_web_search_provider's own guard.
        config = _make_config()
        object.__setattr__(config, "WEB_SEARCH_PROVIDER", "google")

        with pytest.raises(RagConfigurationError, match="google"):
            get_web_search_provider(config)

    def test_duckduckgo_provider_returned_by_default(self) -> None:
        from advanced_rag.tools.web_search import (
            DuckDuckGoSearch,
            get_web_search_provider,
        )

        provider = get_web_search_provider(
            _make_config(WEB_SEARCH_PROVIDER="duckduckgo")
        )

        assert isinstance(provider, DuckDuckGoSearch)

    def test_tavily_returned_when_api_key_present(self) -> None:
        from advanced_rag.tools.web_search import TavilySearch, get_web_search_provider

        provider = get_web_search_provider(
            _make_config(WEB_SEARCH_PROVIDER="tavily", TAVILY_API_KEY="sk-test-key")
        )

        assert isinstance(provider, TavilySearch)


# ─── WebSearchProvider interface ─────────────────────────────────────────────


class TestWebSearchProviderInterface:
    """Ensure the ABC contract is enforced."""

    def test_cannot_instantiate_abstract_base(self) -> None:
        from advanced_rag.tools.web_search import WebSearchProvider

        with pytest.raises(TypeError):
            WebSearchProvider()  # type: ignore[abstract]

    def test_duckduckgo_is_web_search_provider(self) -> None:
        from advanced_rag.tools.web_search import DuckDuckGoSearch, WebSearchProvider

        assert issubclass(DuckDuckGoSearch, WebSearchProvider)

    def test_no_search_is_web_search_provider(self) -> None:
        from advanced_rag.tools.web_search import NoSearch, WebSearchProvider

        assert issubclass(NoSearch, WebSearchProvider)

    def test_tavily_is_web_search_provider(self) -> None:
        from advanced_rag.tools.web_search import TavilySearch, WebSearchProvider

        assert issubclass(TavilySearch, WebSearchProvider)
