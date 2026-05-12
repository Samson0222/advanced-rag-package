"""LangGraph TypedDict state definitions for the CRAG agent graph."""

from typing import TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict):
    """Shared state container passed between every node in the LangGraph CRAG loop.

    Attributes:
        question: The raw user query string driving the current retrieval cycle.
        documents: Retrieved and/or web-fetched LangChain Document chunks for grading/generation.
            Nodes overwrite this field directly; web_search_node manually appends to preserve
            prior chunks rather than relying on a reducer.
        web_fallback: True when grading determines the retrieved documents are insufficient
            and the web_search_node should be invoked.
        generation: The final answer string produced by the generate_node.
        retries: Running count of CRAG retry iterations, used by edges to prevent infinite loops.
        search_mode: The pipeline mode selected at session start ("simple", "advanced", "custom").
            Written by retrieve_node from the LangGraph configurable dict so that conditional
            edge routing functions can read it from state without needing RunnableConfig.
    """

    question: str
    documents: list[Document]
    web_fallback: bool
    generation: str
    retries: int
    search_mode: str
