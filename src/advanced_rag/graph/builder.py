"""LangGraph compilation and MemorySaver setup for the CRAG agent."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from advanced_rag.config import RagConfig
from advanced_rag.core.state import AgentState
from advanced_rag.graph.edges import make_route_after_grading, make_route_after_retrieve
from litellm import Router

from advanced_rag.graph.nodes import (
    make_generate_node,
    make_grade_documents_node,
    make_retrieve_node,
    make_web_search_node,
)
from advanced_rag.retrieval.search import RagSearcher
from advanced_rag.tools.web_search import WebSearchProvider, get_web_search_provider


def build_rag_graph(
    searcher: RagSearcher,
    config: RagConfig,
    web_provider: WebSearchProvider | None = None,
    llm_router: Router | None = None,
):
    """Compile the CRAG LangGraph application with MemorySaver checkpointing.

    Graph topology::

        START
          │
          ▼
        retrieve_node
          │
          ├─[simple mode]────────────────────────────────────────► generate_node
          │                                                               │
          ├─[advanced / custom+USE_CRAG=True]                            END
          │    │
          ▼    ▼
        grade_documents_node ◄──────────────────────┐
          │                                          │
          ├─[web_fallback=True, retries<MAX]──► web_search_node
          │
          └─[web_fallback=False OR retries≥MAX]──► generate_node
                                                         │
                                                        END

    In ``simple`` mode (or ``custom`` with ``USE_CRAG=False``) the graph
    bypasses grading entirely — retrieve goes straight to generate.
    In ``advanced`` or ``custom+USE_CRAG=True`` the full CRAG loop runs.
    After ``web_search_node`` the graph loops back to ``grade_documents_node``
    so the freshly fetched web results are re-graded.  The ``retries`` counter
    prevents infinite cycles.

    Args:
        searcher: The retrieval pipeline bound to ``retrieve_node``.
        config: Application configuration supplying LLM provider strings and
            the web search provider selection.
        web_provider: A :class:`~advanced_rag.tools.web_search.WebSearchProvider`
            instance to use for the CRAG web-search fallback node.  When
            ``None``, the built-in provider is selected from
            ``config.WEB_SEARCH_PROVIDER`` (``"duckduckgo"``, ``"tavily"``, or
            ``"none"``).  Pass any custom subclass of
            :class:`~advanced_rag.tools.web_search.WebSearchProvider` here to
            bypass the built-in registry entirely.
        llm_router: Optional shared :class:`~litellm.Router` for LLM completion
            calls inside the graph nodes.  When provided, grading and generation
            calls route through the Router for automatic key rotation on rate
            limits.  Pass ``None`` to fall back to direct ``litellm.completion()``
            calls reading the key from the environment.

    Returns:
        A compiled :class:`langgraph.graph.state.CompiledStateGraph` with a
        :class:`langgraph.checkpoint.memory.MemorySaver` checkpointer attached
        for short-term thread memory.
    """
    if web_provider is None:
        web_provider = get_web_search_provider(config)

    retrieve = make_retrieve_node(searcher)
    grade = make_grade_documents_node(config, llm_router=llm_router)
    web_search = make_web_search_node(web_provider)
    generate = make_generate_node(config, llm_router=llm_router)

    workflow: StateGraph = StateGraph(AgentState)

    workflow.add_node("retrieve_node", retrieve)
    workflow.add_node("grade_documents_node", grade)
    workflow.add_node("web_search_node", web_search)
    workflow.add_node("generate_node", generate)

    workflow.add_edge(START, "retrieve_node")
    workflow.add_conditional_edges(
        "retrieve_node",
        make_route_after_retrieve(config),
        {
            "grade_documents_node": "grade_documents_node",
            "generate_node": "generate_node",
        },
    )
    workflow.add_conditional_edges(
        "grade_documents_node",
        make_route_after_grading(config),
        {
            "web_search_node": "web_search_node",
            "generate_node": "generate_node",
        },
    )
    # Cycle back: web results are re-graded before generation
    workflow.add_edge("web_search_node", "grade_documents_node")
    workflow.add_edge("generate_node", END)

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)
