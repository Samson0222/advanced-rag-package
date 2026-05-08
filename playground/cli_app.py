"""Interactive CLI for the Advanced RAG package (playground only — not part of the installable package)."""

from __future__ import annotations

import asyncio
import logging
import shlex
import uuid
from pathlib import Path
from typing import Literal

# pdfminer.six emits a verbose WARNING per malformed font descriptor; suppress it
logging.getLogger("pdfminer").setLevel(logging.ERROR)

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
) -> None:
    """Parse, chunk, embed, and upsert one or more documents into the vector store.

    The collection guard prompt is shown once before processing begins.
    Each file is then ingested sequentially; a parse failure skips that file
    and continues with the rest.

    Args:
        file_paths: List of path strings from the user's /ingest command.
        parser: DocumentParser instance for Markdown conversion.
        chunker: MarkdownChunker instance for splitting documents.
        embedder: LiteLLMEmbedder for creating dense vectors.
        store: QdrantVectorStore to persist the chunk vectors.
    """
    # ── Guard: warn if collection already has data (shown once for the batch) ─
    info = store.get_collection_info()
    if info.total_chunks > 0:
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

    initial_state = {
        "question": question,
        "documents": [],
        "web_fallback": False,
        "generation": "",
        "retries": 0,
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

    searcher = RagSearcher(store, embedder, reranker, config)

    with console.status(
        "[bold blue]Compiling LangGraph CRAG...[/bold blue]", spinner="dots"
    ):
        graph = build_rag_graph(searcher=searcher, config=config)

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
        if parts[0].lower() == "/ingest":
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
        else:
            try:
                await _query(raw, graph, thread_config)
            except KeyboardInterrupt:
                console.print("\n[yellow]Query interrupted.[/yellow]")


if __name__ == "__main__":
    asyncio.run(main())
