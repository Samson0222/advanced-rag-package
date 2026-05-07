"""Conditional routing logic for the CRAG agent graph."""

from __future__ import annotations

from typing import Callable

from advanced_rag.config import RagConfig
from advanced_rag.core.state import AgentState


def make_route_after_grading(config: RagConfig) -> Callable[[AgentState], str]:
    """Create a routing function that reads MAX_RETRIES from config.

    Args:
        config: Application configuration supplying ``MAX_RETRIES``.

    Returns:
        A routing callable suitable for use as a LangGraph conditional edge.
        The closure routes to ``"web_search_node"`` when web fallback is needed
        and retries remain, otherwise to ``"generate_node"``.
    """
    max_retries = config.MAX_RETRIES

    def route_after_grading(state: AgentState) -> str:
        """Route to web search, generation, or force-generate when max retries hit.

        Routing priority:
        1. If ``retries >= max_retries``, force ``"generate_node"`` regardless of
           ``web_fallback`` — this breaks the CRAG cycle and prevents infinite loops.
        2. If ``web_fallback`` is ``True``, the retrieved documents were all graded
           irrelevant; route to ``"web_search_node"``.
        3. Otherwise proceed to ``"generate_node"``.

        Args:
            state: The current :class:`~advanced_rag.core.state.AgentState`
                after the grade_documents node has run.

        Returns:
            ``"web_search_node"`` when web fallback is required and retries remain,
            otherwise ``"generate_node"``.
        """
        if state["retries"] >= max_retries:
            return "generate_node"
        if state["web_fallback"]:
            return "web_search_node"
        return "generate_node"

    return route_after_grading
