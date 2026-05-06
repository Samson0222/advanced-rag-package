# RAG_Implementation_Blueprint.md
## Project: Modular Multimodal Agentic RAG Package

### 1. Architectural Objective
Build a strictly decoupled, highly reusable, stateless Python package for Multimodal Retrieval-Augmented Generation (RAG). The system supports a "Simple" (fast, hybrid search) and "Advanced" (agentic, multi-layer reranking, CRAG fallback) mode. 

**Critical Constraint:** The core package MUST NOT include UI frameworks (FastAPI/React) or long-term semantic memory management. It is a pure library designed to be imported into other Agent architectures. Short-term thread memory is managed natively via LangGraph's `MemorySaver`.

---

### 2. Tech Stack Overview
* **Language & Environment:** Python 3.10+, managed via `uv` (`pyproject.toml`).
* **LLM Gateway:** `litellm` (Unified API for local and cloud models).
* **Vector Database:** `qdrant-client` (Local memory/file mode, scalable to cloud).
* **Orchestration & State:** `langgraph`, `langchain-core` (Agentic routing, CRAG, thread memory via `sqlite`).
* **Ingestion Engine:** `markitdown` (Multimodal to Markdown conversion).
* **Configuration Management:** `pydantic`, `pydantic-settings`.
* **Search Fallback:** `duckduckgo-search` (Zero-cost default, Strategy Pattern for Tavily/Google API).
* **Reranking:** `sentence-transformers` (Local cross-encoder) or Cohere API.

---

### 3. Proposed Directory Structure
```text
.
├── pyproject.toml               # uv package dependencies and metadata
├── .env.example                 # Template for API keys and provider toggles
├── README.md
├── src/
│   └── advanced_rag/
│       ├── __init__.py
│       ├── config.py            # Pydantic BaseSettings
│       ├── core/
│       │   ├── __init__.py
│       │   ├── state.py         # LangGraph TypedDict state definitions
│       │   ├── schemas.py       # Pydantic models for chunks/metadata
│       │   └── prompts.py       # XML-tagged prompt templates
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── parser.py        # MarkItDown integration & fallback handlers
│       │   ├── chunker.py       # Heading-aware and token-based splitters
│       │   └── embedder.py      # LiteLLM embedding wrappers
│       ├── retrieval/
│       │   ├── __init__.py
│       │   ├── vector_store.py  # Qdrant BaseVectorStore implementation
│       │   ├── search.py        # Dense/Sparse hybrid search logic
│       │   └── reranker.py      # L1/L2/L3 Middleware (RRF, Cross-encoder)
│       ├── tools/
│       │   ├── __init__.py
│       │   └── web_search.py    # Strategy Pattern: DuckDuckGo/Tavily
│       └── graph/
│           ├── __init__.py
│           ├── nodes.py         # Retrieve, Grade, WebSearch, Generate
│           ├── edges.py         # Conditional routing logic (CRAG)
│           └── builder.py       # LangGraph compilation & MemorySaver setup
└── playground/                  # Local testing (Not part of core package)
    └── cli_app.py               # Rich or standard CLI for local testing
```

---

### 4. Data Structures & Interfaces (Schemas)

#### A. Configuration Schema (`config.py`)
```python
from pydantic_settings import BaseSettings

class RagConfig(BaseSettings):
    # Model Routing
    LLM_PROVIDER: str = "openai" # or "gemini", "ollama"
    EMBEDDING_PROVIDER: str = "openai"
    
    # Vector DB
    QDRANT_PATH: str = ":memory:" # Default to local volatile memory for dev
    QDRANT_COLLECTION: str = "rag_default"
    
    # Web Search Fallback
    WEB_SEARCH_PROVIDER: str = "duckduckgo" # or "tavily", "google", "none"
    TAVILY_API_KEY: str | None = None
    
    # Retrieval Limits
    L1_RETRIEVAL_LIMIT: int = 100
    L3_FINAL_CONTEXT_LIMIT: int = 5
    
    class Config:
        env_file = ".env"
```

#### B. Graph State Schema (`core/state.py`)
```python
from typing import TypedDict, List
from langchain_core.documents import Document

class AgentState(TypedDict):
    question: str
    documents: List[Document]   # The retrieved chunks
    web_fallback: bool          # Flag indicating if we need web search
    generation: str             # The final drafted answer
    retries: int                # Counter to prevent infinite loops
```

#### C. Vector Database Payload Schema (`core/schemas.py`)
```python
from pydantic import BaseModel
from typing import Optional

class ChunkMetadata(BaseModel):
    doc_id: str                 # Original filename/identifier
    chunk_id: str               # Unique UUID for the chunk
    heading_path: Optional[str] # e.g., "# Introduction > ## Background"
    content_type: str = "raw"   # "raw", "summary", "raptor_node", "web_search"
    token_count: int
```

---

### 5. Step-by-Step Implementation Roadmap

#### Phase 1: Core Foundation (Schemas, Config, and Prompts)
- Initialize `pyproject.toml` with uv.
- Implement `config.py` using `pydantic-settings`.
- Define `AgentState` and `ChunkMetadata` in the core module.
- Create the strictly structured XML prompt template in `prompts.py` enforcing the Grounding Rule, Refusal Protocol, and Citation Mandate.

#### Phase 2: Ingestion & Storage Pipeline
- Implement the unified `parser.py` using `markitdown`.
- Build the `chunker.py` to split Markdown cleanly using heading tokens (`#`, `##`) and token-overlap windows.
- Abstract the vector database interactions into a `BaseVectorStore` class and implement the Qdrant version.

**Acceptance Criteria:**  
Ability to pass a PDF, see it converted to Markdown, chunked with heading metadata, embedded via `litellm`, and saved to Qdrant.

#### Phase 3: Retrieval Middleware (Simple & Advanced)
- **L1 Pipeline:** Implement native Qdrant Hybrid Search (Dense + Sparse/BM25).
- **L2 Pipeline:** Implement Reciprocal Rank Fusion (RRF) math utility to merge Dense and Sparse candidate lists.
- **L3 Pipeline:** Implement a reranking middleware (using a local Cross-Encoder via `sentence-transformers`).
- Implement Query Expansion (MQE/HyDE) functions that return multiple query variations.

#### Phase 4: LangGraph Orchestration (Agentic CRAG)
- **Nodes:** Build pure python functions for `retrieve_node`, `grade_documents_node`, `web_search_node`, and `generate_node`.
- **Web Search Strategy:** Implement the Strategy Pattern for `web_search_node` reading `config.WEB_SEARCH_PROVIDER` to route between DuckDuckGo and Tavily.
- **Edges:** Build the conditional logic checking document relevance to trigger the `web_search_node`.
- **Compilation:** Wire the nodes and edges together in `builder.py`, attaching LangGraph's `MemorySaver` (SQLite) for short-term thread memory.

#### Phase 5: Testing & Playground
- Create a simple `cli_app.py` in the `playground/` directory.
- Initialize an interactive chat loop that passes standard string queries into the compiled LangGraph and streams the generated response.
- Add a verbose toggle to print the intermediate graph states (e.g., showing when web search is triggered).


***