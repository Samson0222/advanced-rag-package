"""Interactive CLI for the Advanced RAG package (playground only — not part of the installable package)."""

from __future__ import annotations

import asyncio
import logging
import shlex
import uuid
import warnings
from pathlib import Path
from typing import Literal

# pdfminer.six emits a verbose WARNING per malformed font descriptor; suppress it
logging.getLogger("pdfminer").setLevel(logging.ERROR)

# LangGraph's JsonPlusSerializer warns about a future default change for allowed_objects; suppress until LangGraph stabilises the API
warnings.filterwarnings("ignore", category=DeprecationWarning, module="langgraph")

from litellm import Router  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.markdown import Markdown  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.prompt import Prompt  # noqa: E402
from rich.rule import Rule  # noqa: E402

from advanced_rag.config import RagConfig  # noqa: E402
from advanced_rag.graph.builder import build_rag_graph  # noqa: E402
from advanced_rag.ingestion.chunker import MarkdownChunker  # noqa: E402
from advanced_rag.ingestion.embedder import LiteLLMEmbedder  # noqa: E402
from advanced_rag.ingestion.parser import DocumentParser, ParserError  # noqa: E402
from advanced_rag.retrieval.reranker import CrossEncoderReranker  # noqa: E402
from advanced_rag.retrieval.search import RagSearcher  # noqa: E402
from advanced_rag.retrieval.vector_store import QdrantVectorStore  # noqa: E402

console = Console()

SearchMode = Literal["simple", "advanced", "custom"]


def _build_llm_router(config: RagConfig) -> Router | None:
    """Build a shared LiteLLM Router for LLM completion calls.

    Returns ``None`` when ``GEMINI_API_KEYS`` is empty so all call sites fall
    back gracefully to direct ``litellm.completion()`` using the environment key.

    Args:
        config: Application configuration providing ``LLM_PROVIDER`` and
            ``GEMINI_API_KEYS``.

    Returns:
        A :class:`~litellm.Router` with one deployment per key, or ``None``.
    """
    keys = [k.strip() for k in config.GEMINI_API_KEYS.split(",") if k.strip()]
    if not keys:
        return None
    return Router(
        model_list=[
            {
                "model_name": config.LLM_PROVIDER,
                "litellm_params": {"model": config.LLM_PROVIDER, "api_key": key},
            }
            for key in keys
        ],
        routing_strategy="simple-shuffle",
        cooldown_time=60,
    )

_NODE_LABELS: dict[str, str] = {
    "retrieve_node": "[cyan]Retrieving from vector store[/cyan]",
    "grade_documents_node": "[yellow]Grading document relevance[/yellow]",
    "web_search_node": "[red]Web search fallback triggered![/red]",
    "generate_node": "[green]Generating answer[/green]",
}

_MODE_DESCRIPTIONS: dict[str, str] = {
    "simple": "Fast hybrid search (dense + sparse → RRF, no reranking)",
    "advanced": "Full pipeline: HyDE + hybrid search → RRF → cross-encoder reranking",
    "custom": "Config-driven pipeline (USE_HYDE / USE_SPARSE / USE_RERANKER from .env)",
}

_THREAD_ID = str(uuid.uuid4())


def _ingest(
    file_paths: list[str],
    parser: DocumentParser,
    chunker: MarkdownChunker,
    embedder: LiteLLMEmbedder,
    store: QdrantVectorStore,
    skip_guard: bool = False,
) -> None:
    """Parse, chunk, embed, and upsert one or more documents into the vector store.

    The collection guard prompt is shown once before processing begins unless
    *skip_guard* is ``True`` (used by the ``/update`` command which already
    deleted the old chunks before calling this function).
    Each file is ingested sequentially; a parse failure skips that file and
    continues with the rest.

    Args:
        file_paths: List of path strings from the user's /ingest command.
        parser: DocumentParser instance for Markdown conversion.
        chunker: MarkdownChunker instance for splitting documents.
        embedder: LiteLLMEmbedder for creating dense vectors.
        store: QdrantVectorStore to persist the chunk vectors.
        skip_guard: When ``True``, bypass the append/replace/cancel prompt.
    """
    # ── Guard: warn if collection already has data (shown once for the batch) ─
    info = store.get_collection_info()
    if not skip_guard and info.total_chunks > 0:
        n_docs = len(info.doc_counts)
        console.print(
            f"\n[yellow]Collection '[bold]{store._collection}[/bold]' already "
            f"contains {info.total_chunks} chunk(s) from {n_docs} document(s):[/yellow]"
        )
        for doc_id, count in info.doc_counts.items():
            console.print(f"  [dim]• {doc_id}  ({count} chunks)[/dim]")
        console.print()
        console.print("[dim]  [bold]a[/bold]  Append  — add new document(s) alongside existing ones[/dim]")
        console.print("[dim]  [bold]r[/bold]  Replace — wipe the collection and start fresh[/dim]")
        console.print("[dim]  [bold]c[/bold]  Cancel  — abort this ingest[/dim]")
        console.print(
            "[dim italic]  Tip: to keep existing data safe, rename the "
            f"'{store._collection}' folder in your Qdrant path before replacing.[/dim italic]"
        )
        console.print()
        choice = Prompt.ask("Choice", choices=["a", "r", "c"], default="a")

        if choice == "c":
            console.print("[dim]Ingest cancelled.[/dim]")
            return
        if choice == "r":
            with console.status(
                "[bold blue]Wiping collection...[/bold blue]", spinner="dots"
            ):
                store.clear()
            console.print("[green]✓[/green] Collection cleared — starting fresh\n")

    # ── Ingest each file ───────────────────────────────────────────────────
    for file_path_str in file_paths:
        path = Path(file_path_str.strip())
        console.print(f"\n[bold cyan]── {path.name} ──[/bold cyan]")

        with console.status(
            f"[bold blue]Parsing {path.name}...[/bold blue]", spinner="dots"
        ):
            try:
                markdown = parser.parse(path)
            except ParserError as exc:
                console.print(f"[bold red]Parser error:[/bold red] {exc}")
                continue

        console.print(f"[green]✓[/green] Parsed  → {len(markdown):,} chars")

        with console.status("[bold blue]Chunking...[/bold blue]", spinner="dots"):
            chunks = chunker.chunk(markdown, doc_id=path.name)

        console.print(f"[green]✓[/green] Chunked → {len(chunks)} chunk(s)")

        with console.status(
            "[bold blue]Embedding and storing in Qdrant...[/bold blue]", spinner="dots"
        ):
            texts = [c.content for c in chunks]
            embeddings = embedder.embed(texts)
            store.upsert(chunks, embeddings)

        console.print(f"[green]✓[/green] Stored  → [italic]{store._collection}[/italic]")

    console.print(
        Panel(
            f"[bold green]{len(file_paths)} file(s)[/bold green] ingested successfully.",
            title="[bold]Ingestion Complete[/bold]",
            border_style="green",
        )
    )


async def _query(question: str, graph, thread_config: dict) -> None:
    """Stream the CRAG graph for a question, display node transitions, and render the answer.

    Args:
        question: Raw user question string.
        graph: The compiled LangGraph application.
        thread_config: LangGraph configurable dict carrying the thread_id and search_mode.
    """
    console.print(Rule(style="dim"))

    final_generation: str = ""
    mode = (thread_config.get("configurable") or {}).get("search_mode", "advanced")

    initial_state = {
        "question": question,
        "documents": [],
        "web_fallback": False,
        "generation": "",
        "retries": 0,
        "search_mode": mode,
    }

    with console.status(
        "[bold blue]Processing...[/bold blue]", spinner="dots"
    ) as status:
        async for event in graph.astream(initial_state, config=thread_config):
            for node_name, state_update in event.items():
                label = _NODE_LABELS.get(node_name, f"[white]{node_name}[/white]")
                status.update(f"{label}")
                console.log(f"→ {label}")

                if node_name == "grade_documents_node":
                    web_fallback = state_update.get("web_fallback", False)
                    doc_count = len(state_update.get("documents", []))
                    if web_fallback:
                        console.log(
                            "[yellow]  ↳ No relevant documents — routing to web search[/yellow]"
                        )
                    else:
                        console.log(
                            f"[green]  ↳ {doc_count} relevant document(s) graded in[/green]"
                        )

                if node_name == "web_search_node":
                    doc_count = len(state_update.get("documents", []))
                    console.log(
                        f"[magenta]  ↳ {doc_count} web result(s) fetched[/magenta]"
                    )

                if node_name == "generate_node":
                    final_generation = state_update.get("generation", "")

    console.print()
    if final_generation:
        console.print(
            Panel(
                Markdown(final_generation),
                title="[bold green]Answer[/bold green]",
                border_style="green",
                padding=(1, 2),
            )
        )
    else:
        console.print("[bold red]No answer was generated.[/bold red]")


async def main() -> None:
    """Entry point for the interactive RAG CLI session."""
    console.print(
        Panel(
            "[bold cyan]Advanced RAG — Interactive CLI[/bold cyan]\n\n"
            "[dim]  [bold]/ingest <file> [file2 ...][/bold]  — parse, embed, and store one or more documents\n"
            "  [bold]/update <file>[/bold]               — re-embed a changed file (delete old chunks then ingest)\n"
            "  [bold]/delete <file>[/bold]               — remove all chunks for a file from the knowledge base\n"
            "  [bold]/quit[/bold] or [bold]/exit[/bold]              — end the session\n"
            "  Any other input is treated as a question to the RAG agent[/dim]",
            border_style="cyan",
            padding=(1, 2),
        )
    )

    # ── Configuration ──────────────────────────────────────────────────────────
    with console.status(
        "[bold blue]Loading configuration from .env...[/bold blue]", spinner="dots"
    ):
        config = RagConfig()

    console.print(
        f"[dim]LLM: [bold]{config.LLM_PROVIDER}[/bold]  "
        f"| Embedder: [bold]{config.EMBEDDING_PROVIDER}[/bold]  "
        f"| Qdrant: [bold]{config.QDRANT_PATH}[/bold]  "
        f"| Web search: [bold]{config.WEB_SEARCH_PROVIDER}[/bold][/dim]"
    )
    console.print()

    # ── Mode selection ─────────────────────────────────────────────────────────
    mode: SearchMode = Prompt.ask(
        "[bold cyan]Select search mode[/bold cyan]",
        choices=["simple", "advanced", "custom"],
        default="advanced",
    )
    console.print(
        f"[dim]Mode: [bold]{mode}[/bold] — {_MODE_DESCRIPTIONS[mode]}[/dim]\n"
    )

    # ── Component initialisation ───────────────────────────────────────────────
    with console.status(
        "[bold blue]Loading cross-encoder reranker (downloads model on first run)...[/bold blue]",
        spinner="dots",
    ):
        reranker = CrossEncoderReranker(config)

    console.print("[green]✓[/green] Cross-encoder ready")

    embedder = LiteLLMEmbedder(config)

    with console.status(
        "[bold blue]Connecting to Qdrant...[/bold blue]", spinner="dots"
    ):
        store = QdrantVectorStore(config)

    console.print("[green]✓[/green] Qdrant connected")

    llm_router = _build_llm_router(config)
    searcher = RagSearcher(store, embedder, reranker, config, llm_router=llm_router)

    with console.status(
        "[bold blue]Compiling LangGraph CRAG...[/bold blue]", spinner="dots"
    ):
        graph = build_rag_graph(searcher=searcher, config=config, llm_router=llm_router)

    console.print("[green]✓[/green] Graph compiled\n")

    # ── Shared helpers for the /ingest command ─────────────────────────────────
    parser = DocumentParser()
    chunker = MarkdownChunker()
    thread_config = {
        "configurable": {
            "thread_id": _THREAD_ID,
            "search_mode": mode,
        }
    }

    # ── Chat loop ──────────────────────────────────────────────────────────────
    while True:
        try:
            raw = console.input("\n[bold cyan]You >[/bold cyan] ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Goodbye.[/dim]")
            break

        if not raw:
            continue

        if raw.lower() in ("/quit", "/exit"):
            console.print("[dim]Goodbye.[/dim]")
            break

        parts = raw.split(maxsplit=1)
        cmd = parts[0].lower()

        if cmd == "/ingest":
            raw_args = parts[1].strip() if len(parts) > 1 else ""
            if not raw_args:
                console.print("[bold red]Usage:[/bold red] /ingest <file> [file2 ...]")
            else:
                try:
                    file_paths = shlex.split(raw_args)
                except ValueError as exc:
                    console.print(f"[bold red]Invalid path syntax:[/bold red] {exc}")
                    file_paths = []
                if file_paths:
                    _ingest(file_paths, parser, chunker, embedder, store)

        elif cmd == "/update":
            raw_arg = parts[1].strip() if len(parts) > 1 else ""
            if not raw_arg:
                console.print("[bold red]Usage:[/bold red] /update <file>")
            else:
                try:
                    parsed = shlex.split(raw_arg)
                except ValueError as exc:
                    console.print(f"[bold red]Invalid path syntax:[/bold red] {exc}")
                    parsed = []
                if parsed:
                    file_path_str = parsed[0]
                    doc_name = Path(file_path_str).name
                    with console.status(
                        f"[bold blue]Removing old chunks for '{doc_name}'...[/bold blue]",
                        spinner="dots",
                    ):
                        store.delete_by_source(file_path_str)
                    console.print(
                        f"[green]✓[/green] Old chunks for [bold]{doc_name}[/bold] removed"
                    )
                    _ingest([file_path_str], parser, chunker, embedder, store, skip_guard=True)

        elif cmd == "/delete":
            raw_arg = parts[1].strip() if len(parts) > 1 else ""
            if not raw_arg:
                console.print("[bold red]Usage:[/bold red] /delete <file>")
            else:
                try:
                    parsed = shlex.split(raw_arg)
                except ValueError as exc:
                    console.print(f"[bold red]Invalid path syntax:[/bold red] {exc}")
                    parsed = []
                if parsed:
                    file_path_str = parsed[0]
                    doc_name = Path(file_path_str).name
                    with console.status(
                        f"[bold blue]Deleting chunks for '{doc_name}'...[/bold blue]",
                        spinner="dots",
                    ):
                        store.delete_by_source(file_path_str)
                    console.print(
                        f"[green]✓[/green] All chunks for [bold]{doc_name}[/bold] deleted "
                        f"from [italic]{store._collection}[/italic]"
                    )

        else:
            try:
                await _query(raw, graph, thread_config)
            except KeyboardInterrupt:
                console.print("\n[yellow]Query interrupted.[/yellow]")


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        pass
