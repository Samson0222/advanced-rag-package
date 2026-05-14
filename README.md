# Advanced RAG Package

A pure-Python library for **Multimodal Agentic Retrieval-Augmented Generation (RAG)**. It provides a full pipeline from document ingestion through hybrid search, optional cross-encoder reranking, and a self-correcting CRAG loop — all wired together with LangGraph and LiteLLM so you can swap providers without changing code.

## Features

- **Three retrieval modes** — `simple` (fast hybrid), `advanced` (full agentic pipeline), `custom` (toggle features via config)
- **True hybrid search** — dense (cosine) + sparse (BM25/fastembed) with Reciprocal Rank Fusion
- **Query expansion** — HyDE (hypothetical document embeddings) and MQE (multi-query expansion)
- **Cross-encoder reranking** — local L3 pass with any HuggingFace cross-encoder
- **CRAG loop** — LLM relevance grading with automatic web-search fallback and retry cap
- **Multi-provider LLMs** — any LiteLLM-supported provider (OpenAI, Gemini, Ollama, Anthropic, …)
- **Multi-key rotation** — comma-separated Gemini keys for automatic rate-limit handling
- **Document parsing** — MarkItDown converts PDF, DOCX, PPTX, images, HTML, and more to Markdown
- **Heading-aware chunking** — preserves `#`/`##` breadcrumbs, CJK-aware tokenisation, token-overlap windowing
- **Qdrant vector store** — in-memory (dev) or on-disk (prod)
- **Web search fallback** — DuckDuckGo (free), Tavily, or disabled
- **Thread-safe conversation memory** — LangGraph `MemorySaver` (SQLite-backed per thread)

---

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

---

## Installation

### As a library in your own project

```bash
# with uv (recommended)
uv add git+https://github.com/your-org/advanced-rag-package

# with pip
pip install git+https://github.com/your-org/advanced-rag-package
```

### For local development / running the playground

```bash
git clone https://github.com/your-org/advanced-rag-package
cd advanced-rag-package
uv sync          # installs all dependencies into .venv
cp .env.example .env
# edit .env with your API keys
```

---

## Quick Start

### 1. Configure your environment

Copy `.env.example` to `.env` and fill in your provider keys (see [Configuration](#configuration) for every field).

```bash
cp .env.example .env
```

### 2. Ingest documents

```python
from pathlib import Path
from advanced_rag.config import RagConfig
from advanced_rag.ingestion.parser import DocumentParser
from advanced_rag.ingestion.chunker import MarkdownChunker
from advanced_rag.ingestion.embedder import LiteLLMEmbedder
from advanced_rag.retrieval.vector_store import QdrantVectorStore

config = RagConfig()                        # reads from .env automatically

parser  = DocumentParser()
chunker = MarkdownChunker(max_tokens=512, overlap_tokens=50)
embedder = LiteLLMEmbedder(config)
store   = QdrantVectorStore(config)

# Parse → chunk → embed → store
markdown = parser.parse("docs/report.pdf")
chunks   = chunker.chunk(markdown, doc_id="report.pdf")
vectors  = embedder.embed([c.content for c in chunks])
store.upsert(chunks, vectors)
```

### 3. Query the RAG agent

```python
import asyncio
from advanced_rag.config import RagConfig
from advanced_rag.ingestion.embedder import LiteLLMEmbedder
from advanced_rag.retrieval.vector_store import QdrantVectorStore
from advanced_rag.retrieval.search import RagSearcher
from advanced_rag.retrieval.reranker import CrossEncoderReranker
from advanced_rag.graph.builder import build_rag_graph
from advanced_rag.tools.web_search import get_web_search_provider

config   = RagConfig()
embedder = LiteLLMEmbedder(config)
store    = QdrantVectorStore(config)
reranker = CrossEncoderReranker(config)
searcher = RagSearcher(store, embedder, reranker, config)
web      = get_web_search_provider(config)

graph = build_rag_graph(searcher, config, web_provider=web)

thread = {"configurable": {"thread_id": "session-1"}}

async def ask(question: str) -> str:
    result = await graph.ainvoke(
        {"question": question, "search_mode": "advanced"},
        config=thread,
    )
    return result["generation"]

print(asyncio.run(ask("What are the key findings in the report?")))
```

### 4. Streaming responses

```python
async def ask_stream(question: str) -> None:
    async for event in graph.astream_events(
        {"question": question, "search_mode": "advanced"},
        config=thread,
        version="v2",
    ):
        if event["event"] == "on_chain_end" and event["name"] == "generate_node":
            print(event["data"]["output"]["generation"])
```

---

## Search Modes

| Mode | Pipeline | When to use |
|---|---|---|
| `simple` | L1 dense + sparse → L2 RRF merge | Latency-sensitive; no reranking needed |
| `advanced` | MQE + HyDE + L1 dense + sparse → L2 N-way RRF → L3 cross-encoder → CRAG loop | Best quality; agentic self-correction |
| `custom` | Reads `USE_*` flags from `RagConfig` | Fine-grained control per deployment |

Pass the mode when invoking the graph:

```python
await graph.ainvoke({"question": q, "search_mode": "simple"}, config=thread)
```

---

## Configuration

All settings are read from environment variables (or a `.env` file). Copy `.env.example` and edit as needed.

### LLM & Embedding Providers

| Variable | Default | Description |
|---|---|---|
| `LLM_PROVIDER` | `openai` | LiteLLM model string for generation, e.g. `gemini/gemini-2.5-flash`, `openai/gpt-4o`, `ollama/llama3` |
| `EMBEDDING_PROVIDER` | `openai` | LiteLLM model string for embeddings, e.g. `gemini/text-embedding-004`, `openai/text-embedding-3-large` |
| `GEMINI_API_KEYS` | _(empty)_ | Comma-separated Gemini API keys — enables automatic multi-key load balancing and rate-limit rotation |
| `OPENAI_API_KEY` | _(empty)_ | Standard OpenAI API key (used by LiteLLM automatically) |
| `ANTHROPIC_API_KEY` | _(empty)_ | Anthropic API key for Claude models |

### Vector Database

| Variable | Default | Description |
|---|---|---|
| `QDRANT_PATH` | `:memory:` | Use `:memory:` for in-process volatile storage (dev/testing), or a directory path like `./qdrant_data` for persistent on-disk storage |
| `QDRANT_COLLECTION` | `rag_default` | Name of the Qdrant collection |
| `VECTOR_DIMENSION` | `3072` | Must match the output dimension of your `EMBEDDING_PROVIDER` (e.g. `768` for `text-embedding-004`, `3072` for `text-embedding-3-large`) |

### Web Search Fallback

| Variable | Default | Description |
|---|---|---|
| `WEB_SEARCH_PROVIDER` | `duckduckgo` | `duckduckgo` (free, no key), `tavily` (requires key), or `none` to disable |
| `TAVILY_API_KEY` | _(empty)_ | Required when `WEB_SEARCH_PROVIDER=tavily` |

### Retrieval Limits

| Variable | Default | Description |
|---|---|---|
| `L1_RETRIEVAL_LIMIT` | `100` | Maximum candidates retrieved in the L1 hybrid search pass |
| `L3_FINAL_CONTEXT_LIMIT` | `5` | Maximum chunks passed to the LLM after L3 reranking |
| `MAX_RETRIES` | `2` | Maximum CRAG retry cycles before the loop forces generation |

### Custom Mode Feature Flags

These are only read when `search_mode="custom"`.

| Variable | Default | Description |
|---|---|---|
| `USE_HYDE` | `false` | Enable HyDE (hypothetical document embedding) for query expansion |
| `USE_MQE` | `false` | Enable Multi-Query Expansion — generates N query variants via LLM |
| `USE_SPARSE` | `true` | Include BM25 sparse retrieval alongside dense vectors |
| `USE_RERANKER` | `false` | Enable L3 cross-encoder reranking |
| `USE_CRAG` | `true` | Enable the CRAG grading loop with web-search fallback |

### Reranker

| Variable | Default | Description |
|---|---|---|
| `CROSS_ENCODER_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | HuggingFace model ID for the cross-encoder. Downloaded automatically on first use. |

---

## Programmatic API Reference

### Ingestion

```python
from advanced_rag.ingestion.parser import DocumentParser, ParserError
from advanced_rag.ingestion.chunker import MarkdownChunker
from advanced_rag.ingestion.embedder import LiteLLMEmbedder, EmbeddingError

parser = DocumentParser()
markdown: str = parser.parse("path/to/file.pdf")   # raises ParserError on failure

chunker = MarkdownChunker(max_tokens=512, overlap_tokens=50)
chunks = chunker.chunk(markdown, doc_id="file.pdf") # list[Chunk]

embedder = LiteLLMEmbedder(config)
vectors = embedder.embed([c.content for c in chunks])  # list[list[float]]
```

### Vector Store

```python
from advanced_rag.retrieval.vector_store import QdrantVectorStore, VectorDatabaseError

store = QdrantVectorStore(config)
store.upsert(chunks, vectors)

info = store.get_collection_info()   # CollectionInfo(total_chunks, doc_counts)
store.delete_by_source("file.pdf")  # remove all chunks for a document
store.clear()                        # wipe and recreate collection
```

### Retrieval & Reranking

```python
from advanced_rag.retrieval.search import RagSearcher
from advanced_rag.retrieval.reranker import CrossEncoderReranker, compute_rrf

reranker = CrossEncoderReranker(config)
searcher = RagSearcher(store, embedder, reranker, config)

results = await searcher.search("my question", mode="advanced", top_k=5)
# list[SearchResult] — each has .content, .metadata, .score

# Manual RRF fusion
merged = compute_rrf(list_a, list_b, list_c, k=60)
```

### Graph

```python
from advanced_rag.graph.builder import build_rag_graph

graph = build_rag_graph(
    searcher=searcher,
    config=config,
    web_provider=web,       # optional; uses WEB_SEARCH_PROVIDER from config if None
    llm_router=router,      # optional LiteLLM Router for multi-key load balancing
)

# Invoke
output = await graph.ainvoke(
    {"question": "...", "search_mode": "advanced"},
    config={"configurable": {"thread_id": "my-thread"}},
)
answer: str = output["generation"]
```

### Web Search

```python
from advanced_rag.tools.web_search import get_web_search_provider, DuckDuckGoSearch, TavilySearch

provider = get_web_search_provider(config)          # factory from config
results = provider.search("query", max_results=5)   # list[langchain_core.documents.Document]

# Or instantiate directly
provider = TavilySearch(api_key="tvly-...")
```

---

## Supported File Types (Ingestion)

The `DocumentParser` uses [MarkItDown](https://github.com/microsoft/markitdown) and supports:

| Type | Extensions |
|---|---|
| PDF | `.pdf` |
| Word | `.docx`, `.doc` |
| PowerPoint | `.pptx`, `.ppt` |
| Excel | `.xlsx`, `.xls` |
| Markdown | `.md` |
| Plain text | `.txt` |
| HTML | `.html`, `.htm` |
| Images | `.png`, `.jpg`, `.jpeg`, `.gif`, `.webp` (via OCR) |

---

## Supported LLM Providers

Anything supported by [LiteLLM](https://docs.litellm.ai/docs/providers). Common examples:

| Provider | `LLM_PROVIDER` example | `EMBEDDING_PROVIDER` example |
|---|---|---|
| Google Gemini | `gemini/gemini-2.5-flash` | `gemini/text-embedding-004` |
| OpenAI | `openai/gpt-4o` | `openai/text-embedding-3-large` |
| Anthropic | `anthropic/claude-sonnet-4-5` | _(use a separate embedding provider)_ |
| Ollama (local) | `ollama/llama3` | `ollama/nomic-embed-text` |
| Azure OpenAI | `azure/gpt-4o` | `azure/text-embedding-3-large` |

> **Tip — Gemini multi-key rotation:** Set `GEMINI_API_KEYS=key1,key2,key3` (comma-separated). The embedder and LLM router will distribute calls across keys and automatically rotate when one hits a rate limit.

---

## Playground CLI

The interactive CLI in `playground/cli_app.py` is **not part of the installable package** — it is a local development and testing tool.

```bash
uv run python playground/cli_app.py
```

On startup, choose a search mode (`simple` / `advanced` / `custom`), then use slash commands or type questions:

| Command | Example | Description |
|---|---|---|
| `/ingest <file> [file2 …]` | `/ingest report.pdf notes.docx` | Parse, chunk, embed, and store documents. Prompts for append/replace/cancel if the collection already contains data. |
| `/update <file>` | `/update report.pdf` | Delete all existing chunks for the file then re-ingest it. |
| `/delete <file>` | `/delete report.pdf` | Remove all chunks for the file from the knowledge base. |
| `/quit` or `/exit` | — | End the session. |
| Any other text | `What is the main argument?` | Send a question to the RAG agent. |

---

## Running Tests

```bash
uv run python -m pytest                                        # all tests
uv run python -m pytest tests/path/to/test_file.py::test_name  # single test
```

All external calls (LiteLLM, Qdrant) are mocked in unit tests — no live API keys needed.

---

## Development

```bash
uv run ruff check .    # lint
uv run ruff format .   # format
```

See [CLAUDE.md](CLAUDE.md) for coding conventions (type hints, docstrings, Pydantic V2, imports).
