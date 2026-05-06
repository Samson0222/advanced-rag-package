"""LangGraph compilation and MemorySaver setup for the CRAG agent."""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from advanced_rag.config import RagConfig
from advanced_rag.core.state import AgentState
from advanced_rag.graph.edges import route_after_grading
from advanced_rag.graph.nodes import (
    make_generate_node,
    make_grade_documents_node,
    make_retrieve_node,
    make_web_search_node,
)
from advanced_rag.retrieval.search import AdvancedSearcher
from advanced_rag.tools.web_search import WebSearchProvider, get_web_search_provider


def build_rag_graph(
    searcher: AdvancedSearcher,
    config: RagConfig,
    web_provider: WebSearchProvider | None = None,
):
    """Compile the CRAG LangGraph application with MemorySaver checkpointing.

    Graph topology::

        START
          │
          ▼
        retrieve_node
          │
          ▼
        grade_documents_node
          │
          ├─[web_fallback=True]──► web_search_node ─┐
          │                                           │
          └─[web_fallback=False]────────────────────► generate_node
                                                       │
                                                      END

    Args:
        searcher: The retrieval pipeline bound to ``retrieve_node``.
        config: Application configuration supplying LLM provider strings and
            the web search provider selection.
        web_provider: Optional pre-built :class:`~advanced_rag.tools.web_search.WebSearchProvider`.
            When ``None``, one is instantiated via
            :func:`~advanced_rag.tools.web_search.get_web_search_provider`
            using *config*.

    Returns:
        A compiled :class:`langgraph.graph.state.CompiledStateGraph` with a
        :class:`langgraph.checkpoint.memory.MemorySaver` checkpointer attached
        for short-term thread memory.
    """
    if web_provider is None:
        web_provider = get_web_search_provider(config)

    retrieve = make_retrieve_node(searcher)
    grade = make_grade_documents_node(config)
    web_search = make_web_search_node(web_provider)
    generate = make_generate_node(config)

    workflow: StateGraph = StateGraph(AgentState)

    workflow.add_node("retrieve_node", retrieve)
    workflow.add_node("grade_documents_node", grade)
    workflow.add_node("web_search_node", web_search)
    workflow.add_node("generate_node", generate)

    workflow.add_edge(START, "retrieve_node")
    workflow.add_edge("retrieve_node", "grade_documents_node")
    workflow.add_conditional_edges(
        "grade_documents_node",
        route_after_grading,
        {
            "web_search_node": "web_search_node",
            "generate_node": "generate_node",
        },
    )
    workflow.add_edge("web_search_node", "generate_node")
    workflow.add_edge("generate_node", END)

    checkpointer = MemorySaver()
    return workflow.compile(checkpointer=checkpointer)
