"""LangGraph TypedDict state definitions for the CRAG agent graph."""

import operator
from typing import Annotated, TypedDict

from langchain_core.documents import Document


class AgentState(TypedDict):
    """Shared state container passed between every node in the LangGraph CRAG loop.

    Attributes:
        question: The raw user query string driving the current retrieval cycle.
        documents: Retrieved and/or web-fetched LangChain Document chunks for grading/generation.
            Uses operator.add as the LangGraph reducer so parallel nodes append rather than
            overwrite — without this annotation, concurrent writes silently drop chunks.
        web_fallback: True when grading determines the retrieved documents are insufficient
            and the web_search_node should be invoked.
        generation: The final answer string produced by the generate_node.
        retries: Running count of CRAG retry iterations, used by edges to prevent infinite loops.
    """

    question: str
    documents: Annotated[list[Document], operator.add]
    web_fallback: bool
    generation: str
    retries: int
