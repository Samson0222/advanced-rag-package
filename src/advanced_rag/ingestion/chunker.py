"""Heading-aware Markdown chunker with token-overlap windowing."""

from __future__ import annotations

import re
import uuid

from advanced_rag.core.schemas import Chunk, ChunkMetadata

# Matches CJK Unified Ideographs, Extension A, Compatibility Ideographs,
# Japanese Hiragana/Katakana, and Korean Hangul Syllables.
_CJK_RE = re.compile(
    r"[一-鿿"  # CJK Unified Ideographs
    r"㐀-䶿"  # CJK Extension A
    r"豈-﫿"  # CJK Compatibility Ideographs
    r"぀-ヿ"  # Japanese Hiragana / Katakana
    r"가-힯]"  # Korean Hangul Syllables
)

# Matches the start of a Markdown code fence (``` optionally followed by a language tag).
_FENCE_RE = re.compile(r"^\s{0,3}```")


def _tokenize(text: str) -> list[str]:
    """Split text into tokens treating each CJK character as one independent token.

    Non-CJK content is split by whitespace.  This avoids the mismatch between
    byte-level subword tokenisers (which split CJK chars individually) and a naïve
    whitespace split (which would count an entire CJK sentence as a single token).

    Args:
        text: Input string.

    Returns:
        Ordered list of token strings.
    """
    tokens: list[str] = []
    current: list[str] = []

    for ch in text:
        if _CJK_RE.match(ch):
            if current:
                word = "".join(current).strip()
                if word:
                    tokens.append(word)
                current = []
            tokens.append(ch)
        elif ch.isspace():
            if current:
                word = "".join(current).strip()
                if word:
                    tokens.append(word)
                current = []
        else:
            current.append(ch)

    if current:
        word = "".join(current).strip()
        if word:
            tokens.append(word)

    return tokens


def _build_heading_path(h1: str | None, h2: str | None) -> str | None:
    """Combine H1 and H2 labels into a breadcrumb string.

    Args:
        h1: The current H1 heading string (e.g. ``"# Introduction"``), or ``None``.
        h2: The current H2 heading string (e.g. ``"## Background"``), or ``None``.

    Returns:
        A breadcrumb like ``"# Introduction > ## Background"``, a single heading,
        or ``None`` when both are absent.
    """
    if h1 and h2:
        return f"{h1} > {h2}"
    if h1:
        return h1
    if h2:
        return h2
    return None


def _parse_sections(text: str) -> list[tuple[str | None, str]]:
    """Split Markdown text into (heading_path, content) sections.

    H1 headings (``# …``) reset both H1 and H2 context.
    H2 headings (``## …``) reset only H2 context under the current H1.
    Content before any heading gets ``heading_path=None``.

    Args:
        text: Raw Markdown string.

    Returns:
        Ordered list of ``(heading_path, content)`` pairs, skipping pairs
        where content is empty after stripping.
    """
    # Patterns must NOT match deeper levels (###, ####, …)
    h1_re = re.compile(r"^#(?!#)\s+(.+)", re.MULTILINE)
    h2_re = re.compile(r"^##(?!#)\s+(.+)", re.MULTILINE)

    lines = text.splitlines()
    sections: list[tuple[str | None, str]] = []
    current_h1: str | None = None
    current_h2: str | None = None
    current_lines: list[str] = []
    in_code_block: bool = False

    def _flush() -> None:
        content = "\n".join(current_lines).strip()
        if content:
            sections.append((_build_heading_path(current_h1, current_h2), content))

    for line in lines:
        # Toggle code-fence state; a '#' inside a code block is NOT a heading.
        if _FENCE_RE.match(line):
            in_code_block = not in_code_block
            current_lines.append(line)
            continue

        if not in_code_block and h1_re.match(line):
            _flush()
            current_lines = []
            current_h1 = f"# {h1_re.match(line).group(1).strip()}"  # type: ignore[union-attr]
            current_h2 = None
        elif not in_code_block and h2_re.match(line):
            _flush()
            current_lines = []
            current_h2 = f"## {h2_re.match(line).group(1).strip()}"  # type: ignore[union-attr]
        else:
            current_lines.append(line)

    _flush()
    return sections


class MarkdownChunker:
    """Splits Markdown text into :class:`~advanced_rag.core.schemas.Chunk` objects.

    Primary split: heading boundaries (``#`` H1, ``##`` H2).
    Secondary split: token-based sliding window with overlap for oversized sections.
    Token count is approximated as word count (whitespace-delimited tokens).

    Attributes:
        max_tokens: Maximum word count per chunk before windowing is applied.
        overlap_tokens: Number of words shared between consecutive windowed chunks.

    Example:
        >>> chunker = MarkdownChunker(max_tokens=512, overlap_tokens=50)
        >>> chunks = chunker.chunk(markdown_text, doc_id="report.pdf")
    """

    def __init__(self, max_tokens: int = 512, overlap_tokens: int = 50) -> None:
        """Initialise the chunker with windowing parameters.

        Args:
            max_tokens: Maximum number of words (approximate tokens) per chunk.
            overlap_tokens: Number of words repeated at the start of each successive
                windowed chunk to preserve context continuity.
        """
        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens

    def chunk(self, text: str, doc_id: str) -> list[Chunk]:
        """Split Markdown text into chunks with heading-path metadata.

        Args:
            text: Raw Markdown string to chunk.
            doc_id: Identifier of the source document (e.g. filename).

        Returns:
            Ordered list of :class:`~advanced_rag.core.schemas.Chunk` objects.
            Returns an empty list for blank input.
        """
        if not text.strip():
            return []

        sections = _parse_sections(text)
        chunks: list[Chunk] = []
        for heading_path, content in sections:
            chunks.extend(self._window(content, heading_path, doc_id))
        return chunks

    # ── private helpers ──────────────────────────────────────────────────────

    def _window(
        self, content: str, heading_path: str | None, doc_id: str
    ) -> list[Chunk]:
        """Apply sliding-window splitting to a single section's content.

        Uses CJK-aware tokenisation so a block of Chinese/Japanese/Korean text
        is not treated as a single token by whitespace splitting.

        Args:
            content: Section text (already stripped).
            heading_path: Heading breadcrumb for this section.
            doc_id: Source document identifier.

        Returns:
            One or more :class:`~advanced_rag.core.schemas.Chunk` objects.
        """
        tokens = _tokenize(content)
        if len(tokens) <= self.max_tokens:
            return [self._make_chunk(content, tokens, heading_path, doc_id)]

        result: list[Chunk] = []
        start = 0
        while start < len(tokens):
            end = min(start + self.max_tokens, len(tokens))
            window_tokens = tokens[start:end]
            result.append(
                self._make_chunk(
                    " ".join(window_tokens), window_tokens, heading_path, doc_id
                )
            )
            if end == len(tokens):
                break
            start = end - self.overlap_tokens
        return result

    @staticmethod
    def _make_chunk(
        content: str,
        tokens: list[str],
        heading_path: str | None,
        doc_id: str,
    ) -> Chunk:
        """Create a single :class:`~advanced_rag.core.schemas.Chunk`.

        Args:
            content: The chunk's text content.
            tokens: Pre-tokenised list used for token_count.
            heading_path: Heading breadcrumb.
            doc_id: Source document identifier.

        Returns:
            A fully populated :class:`~advanced_rag.core.schemas.Chunk`.
        """
        return Chunk(
            content=content,
            metadata=ChunkMetadata(
                doc_id=doc_id,
                chunk_id=str(uuid.uuid4()),
                heading_path=heading_path,
                content_type="raw",
                token_count=len(tokens),
            ),
        )
