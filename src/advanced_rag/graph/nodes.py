"""Pure node factory functions for the LangGraph CRAG agent graph."""

from __future__ import annotations

from collections.abc import Awaitable
from typing import Callable

import litellm
from langchain_core.documents import Document
from langchain_core.runnables import RunnableConfig
from litellm import Router

from advanced_rag.config import RagConfig
from advanced_rag.core.prompts import RAG_SYSTEM_PROMPT
from advanced_rag.core.state import AgentState
from advanced_rag.retrieval.search import RagSearcher
from advanced_rag.tools.web_search import WebSearchProvider

_GRADE_PROMPT_TEMPLATE: str = (
    "You are a relevance grader. Given a user question and a document chunk, "
    "decide whether the chunk is useful for answering the question.\n\n"
    "Question: {question}\n\n"
    "Document: {content}\n\n"
    "Reply with 'yes' if the document is relevant, or 'no' if it is not. "
    "Output only one word."
)


def make_retrieve_node(
    searcher: RagSearcher,
) -> Callable[[AgentState, RunnableConfig], Awaitable[dict]]:
    """Create an async retrieve node bound to *searcher*.

    The node reads ``search_mode`` from the LangGraph configurable dict
    (defaulting to ``"advanced"``) and passes it to
    :meth:`~advanced_rag.retrieval.search.RagSearcher.search`.  This lets
    the CLI select the mode at invocation time without rebuilding the graph.

    Args:
        searcher: The retrieval pipeline used to fetch candidate chunks.

    Returns:
        An async node callable: ``async (AgentState, RunnableConfig) -> dict``
        with the ``documents`` key.
    """

    async def retrieve_node(state: AgentState, config: RunnableConfig) -> dict:
        configurable = config.get("configurable") or {}
        mode = configurable.get("search_mode", "advanced")
        results = await searcher.search(state["question"], mode=mode)
        documents: list[Document] = [
            Document(
                page_content=r.content,
                metadata=r.metadata.model_dump(),
            )
            for r in results
        ]
        return {"documents": documents, "search_mode": mode}

    return retrieve_node


def make_grade_documents_node(
    config: RagConfig,
    llm_router: Router | None = None,
) -> Callable[[AgentState], dict]:
    """Create a grade_documents node bound to *config*.

    Each document in the current state is individually graded for relevance
    to the user question via a single LLM call. Documents scored ``'no'`` are
    discarded. When no relevant documents remain, ``web_fallback`` is set to
    ``True`` to trigger the web search branch.  The ``retries`` counter is
    incremented on every pass to allow the cyclic CRAG loop to detect when the
    maximum number of retry iterations has been reached.

    Args:
        config: Application config providing the LLM model string.
        llm_router: Optional shared :class:`~litellm.Router` for multi-key load
            balancing.  When provided, grading calls route through the Router so
            that rate-limited keys are automatically rotated.

    Returns:
        A node callable: ``(AgentState) -> dict`` with ``documents``,
        ``web_fallback``, and ``retries`` keys.
    """
    complete = llm_router.completion if llm_router is not None else litellm.completion

    def grade_documents_node(state: AgentState) -> dict:
        question = state["question"]
        documents = state["documents"]
        current_retries = state.get("retries", 0)

        if not documents:
            return {
                "documents": [],
                "web_fallback": True,
                "retries": current_retries + 1,
            }

        filtered: list[Document] = []
        for doc in documents:
            prompt = _GRADE_PROMPT_TEMPLATE.format(
                question=question,
                content=doc.page_content,
            )
            response = complete(
                model=config.LLM_PROVIDER,
                messages=[{"role": "user", "content": prompt}],
            )
            grade = response.choices[0].message.content.strip().lower()
            if "yes" in grade:
                filtered.append(doc)

        web_fallback = len(filtered) == 0
        return {
            "documents": filtered,
            "web_fallback": web_fallback,
            "retries": current_retries + 1,
        }

    return grade_documents_node


def make_web_search_node(
    provider: WebSearchProvider,
) -> Callable[[AgentState], dict]:
    """Create a web_search node bound to *provider*.

    Replaces the current document set with results from the web search
    provider. This node is only reached when grading determines that all
    retrieved chunks were irrelevant.

    Args:
        provider: The :class:`~advanced_rag.tools.web_search.WebSearchProvider`
            used to fetch web results.

    Returns:
        A node callable: ``(AgentState) -> dict`` with the ``documents`` key.
    """

    def web_search_node(state: AgentState) -> dict:
        existing_docs = state.get("documents", [])
        web_docs = provider.search(state["question"])
        return {"documents": existing_docs + web_docs}

    return web_search_node


def make_generate_node(
    config: RagConfig,
    llm_router: Router | None = None,
) -> Callable[[AgentState], dict]:
    """Create a generate node bound to *config*.

    Assembles a context string from all documents in state, injects it into
    the structured RAG system prompt (which enforces citation and grounding
    rules), and calls the LLM to produce the final answer.

    Args:
        config: Application config providing the LLM model string.
        llm_router: Optional shared :class:`~litellm.Router` for multi-key load
            balancing.  When provided, generation calls route through the Router
            so that rate-limited keys are automatically rotated.

    Returns:
        A node callable: ``(AgentState) -> dict`` with the ``generation`` key.
    """
    complete = llm_router.completion if llm_router is not None else litellm.completion

    def generate_node(state: AgentState) -> dict:
        question = state["question"]
        documents = state["documents"]

        context_parts: list[str] = []
        for doc in documents[: config.L3_FINAL_CONTEXT_LIMIT]:
            doc_id = doc.metadata.get("doc_id", "web")
            chunk_id = doc.metadata.get("chunk_id", "N/A")
            context_parts.append(
                f"[Source: {doc_id}, Chunk: {chunk_id}]\n{doc.page_content}"
            )
        context_string = "\n\n---\n\n".join(context_parts)

        prompt = RAG_SYSTEM_PROMPT.format(
            context_string=context_string,
            user_query=question,
        )
        response = complete(
            model=config.LLM_PROVIDER,
            messages=[{"role": "user", "content": prompt}],
        )
        generation = response.choices[0].message.content.strip()
        return {"generation": generation}

    return generate_node
