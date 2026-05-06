"""Conditional routing logic for the CRAG agent graph."""

from __future__ import annotations

from advanced_rag.core.state import AgentState


def route_after_grading(state: AgentState) -> str:
    """Route to web search or generation based on the grading outcome.

    If ``web_fallback`` is ``True``, the retrieved documents were all graded as
    irrelevant and the web search fallback should be invoked. Otherwise the
    pipeline proceeds directly to the generate node.

    Args:
        state: The current :class:`~advanced_rag.core.state.AgentState`
            after the grade_documents node has run.

    Returns:
        ``"web_search_node"`` when web fallback is required, otherwise
        ``"generate_node"``.
    """
    if state["web_fallback"]:
        return "web_search_node"
    return "generate_node"
