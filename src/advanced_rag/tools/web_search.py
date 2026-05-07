"""Web search strategy providers for the CRAG fallback node."""

from __future__ import annotations

import json
import logging
import urllib.request
from abc import ABC, abstractmethod

from duckduckgo_search import DDGS
from langchain_core.documents import Document

from advanced_rag.config import RagConfig, RagConfigurationError

logger = logging.getLogger(__name__)


class WebSearchProvider(ABC):
    """Abstract interface for web search backends.

    Concrete implementations must return results as LangChain Documents
    with Markdown-formatted ``page_content`` so the generate node can cite
    them uniformly alongside vector-retrieved chunks.

    **Bringing your own provider:**  Subclass this ABC, implement :meth:`search`,
    and pass your instance directly to :func:`~advanced_rag.graph.builder.build_rag_graph`
    via the ``web_provider`` argument — no config changes required::

        class MySearch(WebSearchProvider):
            def search(self, query: str, max_results: int = 5) -> list[Document]:
                ...  # call your API here

        graph = build_rag_graph(searcher=searcher, config=config, web_provider=MySearch())
    """

    @abstractmethod
    def search(self, query: str, max_results: int = 5) -> list[Document]:
        """Execute a web search and return results as LangChain Documents.

        Args:
            query: The search query string.
            max_results: Maximum number of results to return.

        Returns:
            A list of :class:`langchain_core.documents.Document` objects
            where each ``page_content`` is Markdown-formatted text.
        """


class DuckDuckGoSearch(WebSearchProvider):
    """Web search provider backed by DuckDuckGo (zero-cost, no API key required).

    Uses the ``duckduckgo-search`` library to fetch organic results and
    formats each one as a Markdown chunk compatible with the generate node's
    citation mandate.
    """

    def search(self, query: str, max_results: int = 5) -> list[Document]:
        """Search DuckDuckGo and return results as Markdown-formatted Documents.

        Args:
            query: The search query string.
            max_results: Maximum number of results to fetch.

        Returns:
            A list of Documents. Each ``page_content`` follows the template
            ``**{title}**\\n\\n{body}\\n\\n[Source]({url})``.
            The ``metadata`` dict contains ``url``, ``title``, ``source``,
            ``doc_id``, and ``chunk_id`` fields.
        """
        with DDGS() as ddgs:
            raw_results = ddgs.text(query, max_results=max_results)

        docs: list[Document] = []
        for r in raw_results or []:
            content = f"**{r['title']}**\n\n{r['body']}\n\n[Source]({r['href']})"
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "url": r["href"],
                        "title": r["title"],
                        "source": "web_search",
                        "doc_id": r["href"],
                        "chunk_id": r["href"],
                    },
                )
            )
        return docs


class TavilySearch(WebSearchProvider):
    """Web search provider backed by the Tavily AI search API.

    Requires a valid ``TAVILY_API_KEY``. Results are fetched via the Tavily
    REST API using the standard library ``urllib`` to avoid additional
    package dependencies.

    Attributes:
        _api_key: The Tavily API key used to authenticate requests.
    """

    def __init__(self, api_key: str) -> None:
        """Initialise Tavily with an API key.

        Args:
            api_key: A valid Tavily API key (e.g. ``"tvly-…"``).
        """
        self._api_key = api_key

    def search(self, query: str, max_results: int = 5) -> list[Document]:
        """Search Tavily and return results as Markdown-formatted Documents.

        Args:
            query: The search query string.
            max_results: Maximum number of results to fetch.

        Returns:
            A list of Documents with Markdown-formatted content and URL metadata.
            Returns an empty list if the API request fails or times out.
        """
        payload = json.dumps(
            {
                "api_key": self._api_key,
                "query": query,
                "max_results": max_results,
            }
        ).encode()

        req = urllib.request.Request(
            "https://api.tavily.com/search",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req) as response:
                data = json.loads(response.read())
        except Exception as e:
            logger.error("Tavily API request failed: %s", e)
            return []

        docs: list[Document] = []
        for r in data.get("results", []):
            title = r.get("title", "")
            body = r.get("content", "")
            url = r.get("url", "")
            content = f"**{title}**\n\n{body}\n\n[Source]({url})"
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "url": url,
                        "title": title,
                        "source": "web_search",
                        "doc_id": url,
                        "chunk_id": url,
                    },
                )
            )
        return docs


class NoSearch(WebSearchProvider):
    """Null web search provider that always returns an empty list.

    Used when ``WEB_SEARCH_PROVIDER="none"`` in config, effectively disabling
    the web-search fallback branch of the CRAG loop.
    """

    def search(self, query: str, max_results: int = 5) -> list[Document]:
        """Return an empty list without performing any network request.

        Args:
            query: Ignored.
            max_results: Ignored.

        Returns:
            An empty list.
        """
        return []


def get_web_search_provider(config: RagConfig) -> WebSearchProvider:
    """Instantiate the correct built-in :class:`WebSearchProvider` from configuration.

    Reads ``config.WEB_SEARCH_PROVIDER`` and returns the matching built-in
    provider (``"duckduckgo"``, ``"tavily"``, or ``"none"``).  For
    ``"tavily"``, ``config.TAVILY_API_KEY`` must be set.

    This factory only covers the three built-in providers.  To use a custom
    provider, skip this function and pass your instance directly to
    :func:`~advanced_rag.graph.builder.build_rag_graph` via ``web_provider``.

    Args:
        config: Application configuration with ``WEB_SEARCH_PROVIDER`` and
            optionally ``TAVILY_API_KEY`` fields.

    Returns:
        A concrete :class:`WebSearchProvider` instance.

    Raises:
        RagConfigurationError: If the provider is ``"tavily"`` but
            ``TAVILY_API_KEY`` is not configured, or if the provider name is
            not recognised.
    """
    provider = config.WEB_SEARCH_PROVIDER.lower()

    if provider == "duckduckgo":
        return DuckDuckGoSearch()

    if provider == "tavily":
        if not config.TAVILY_API_KEY:
            raise RagConfigurationError(
                "TAVILY_API_KEY must be set in the environment when "
                "WEB_SEARCH_PROVIDER='tavily'."
            )
        return TavilySearch(api_key=config.TAVILY_API_KEY)

    if provider == "none":
        return NoSearch()

    raise RagConfigurationError(
        f"Unknown WEB_SEARCH_PROVIDER '{config.WEB_SEARCH_PROVIDER}'. "
        "Valid values are: 'duckduckgo', 'tavily', 'none'."
    )
