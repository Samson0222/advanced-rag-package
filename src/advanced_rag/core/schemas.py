"""Pydantic V2 data models for vector database payloads."""

from typing import Literal

from pydantic import BaseModel


class ChunkMetadata(BaseModel):
    """Metadata payload stored alongside each vector in the Qdrant collection.

    Attributes:
        doc_id: Original filename or unique identifier of the source document.
        chunk_id: UUID string uniquely identifying this chunk within the collection.
        heading_path: Breadcrumb of Markdown headings leading to this chunk (e.g. "# Intro > ## Setup"),
            or None for documents without heading structure.
        content_type: Semantic category of the chunk content.
            Valid values: "raw", "summary", "raptor_node", "web_search".
        token_count: Number of tokens in the chunk as counted by the embedding tokenizer.
    """

    doc_id: str
    chunk_id: str
    heading_path: str | None = None
    content_type: Literal["raw", "summary", "raptor_node", "web_search"] = "raw"
    token_count: int


class Chunk(BaseModel):
    """A text chunk paired with its vector database metadata.

    Attributes:
        content: The raw text content of this chunk.
        metadata: The associated ChunkMetadata describing provenance and type.
    """

    content: str
    metadata: ChunkMetadata
