"""MarkItDown-based document parser with fallback error handling."""

from __future__ import annotations

from pathlib import Path

from markitdown import MarkItDown


class ParserError(Exception):
    """Raised when a document cannot be parsed into Markdown."""


class DocumentParser:
    """Converts documents of various formats to Markdown using MarkItDown.

    Wraps the MarkItDown library and normalises all conversion errors into
    :class:`ParserError` so callers have a single exception type to handle.

    Example:
        >>> parser = DocumentParser()
        >>> markdown = parser.parse("report.pdf")
    """

    def __init__(self) -> None:
        """Initialise the underlying MarkItDown converter."""
        self._converter = MarkItDown()

    def parse(self, file_path: str | Path) -> str:
        """Convert a file to a Markdown string.

        Args:
            file_path: Absolute or relative path to the source document.
                Accepts both :class:`str` and :class:`pathlib.Path`.

        Returns:
            The full Markdown text extracted from the document.

        Raises:
            ParserError: If the file does not exist or MarkItDown fails.
        """
        path = Path(file_path)
        if not path.exists():
            raise ParserError(f"File not found: {file_path}")
        try:
            result = self._converter.convert(str(path))
            return result.text_content
        except Exception as exc:
            raise ParserError(f"Failed to parse '{file_path}': {exc}") from exc
