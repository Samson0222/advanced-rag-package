"""Tests for Phase 2 ingestion modules: DocumentParser, MarkdownChunker, LiteLLMEmbedder."""

from __future__ import annotations

import uuid
from pathlib import Path
from unittest.mock import Mock, patch

import pytest


class TestDocumentParser:
    """Tests for DocumentParser using MarkItDown."""

    def test_parse_returns_markdown_string(self, tmp_path: Path) -> None:
        """parse() returns the text_content string from MarkItDown's result."""
        test_file = tmp_path / "doc.txt"
        test_file.write_text("Hello world")

        mock_result = Mock()
        mock_result.text_content = "# Hello\n\nworld"

        with patch("advanced_rag.ingestion.parser.MarkItDown") as mock_cls:
            mock_cls.return_value.convert.return_value = mock_result
            from advanced_rag.ingestion.parser import DocumentParser

            parser = DocumentParser()
            result = parser.parse(str(test_file))

        assert result == "# Hello\n\nworld"

    def test_parse_returns_str_type(self, tmp_path: Path) -> None:
        """parse() return value is always a str."""
        test_file = tmp_path / "doc.pdf"
        test_file.write_bytes(b"%PDF fake")

        mock_result = Mock()
        mock_result.text_content = "some markdown"

        with patch("advanced_rag.ingestion.parser.MarkItDown") as mock_cls:
            mock_cls.return_value.convert.return_value = mock_result
            from advanced_rag.ingestion.parser import DocumentParser

            parser = DocumentParser()
            result = parser.parse(str(test_file))

        assert isinstance(result, str)

    def test_parse_calls_convert_with_str_path(self, tmp_path: Path) -> None:
        """parse() passes a string path to MarkItDown.convert()."""
        test_file = tmp_path / "report.docx"
        test_file.write_bytes(b"fake docx")

        mock_result = Mock()
        mock_result.text_content = "content"

        with patch("advanced_rag.ingestion.parser.MarkItDown") as mock_cls:
            mock_instance = mock_cls.return_value
            mock_instance.convert.return_value = mock_result
            from advanced_rag.ingestion.parser import DocumentParser

            parser = DocumentParser()
            parser.parse(str(test_file))

        mock_instance.convert.assert_called_once_with(str(test_file))

    def test_parse_accepts_path_object(self, tmp_path: Path) -> None:
        """parse() accepts a pathlib.Path in addition to a string."""
        test_file = tmp_path / "doc.txt"
        test_file.write_text("content")

        mock_result = Mock()
        mock_result.text_content = "converted"

        with patch("advanced_rag.ingestion.parser.MarkItDown") as mock_cls:
            mock_cls.return_value.convert.return_value = mock_result
            from advanced_rag.ingestion.parser import DocumentParser

            parser = DocumentParser()
            result = parser.parse(test_file)

        assert result == "converted"

    def test_parse_missing_file_raises_parser_error(self) -> None:
        """parse() raises ParserError when the file does not exist."""
        from advanced_rag.ingestion.parser import DocumentParser, ParserError

        parser = DocumentParser()
        with pytest.raises(ParserError):
            parser.parse("/nonexistent/path/file.pdf")

    def test_parse_markitdown_exception_raises_parser_error(
        self, tmp_path: Path
    ) -> None:
        """parse() wraps any MarkItDown exception in ParserError."""
        test_file = tmp_path / "broken.pdf"
        test_file.write_bytes(b"corrupt")

        with patch("advanced_rag.ingestion.parser.MarkItDown") as mock_cls:
            mock_cls.return_value.convert.side_effect = RuntimeError("parse failed")
            from advanced_rag.ingestion.parser import DocumentParser, ParserError

            parser = DocumentParser()
            with pytest.raises(ParserError):
                parser.parse(str(test_file))

    def test_parse_empty_text_content_raises_parser_error(
        self, tmp_path: Path
    ) -> None:
        """parse() raises ParserError when MarkItDown returns empty or whitespace-only text."""
        test_file = tmp_path / "empty.pdf"
        test_file.write_bytes(b"fake content")

        mock_result = Mock()
        mock_result.text_content = "   \n  "  # whitespace only

        with patch("advanced_rag.ingestion.parser.MarkItDown") as mock_cls:
            mock_cls.return_value.convert.return_value = mock_result
            from advanced_rag.ingestion.parser import DocumentParser, ParserError

            parser = DocumentParser()
            with pytest.raises(ParserError, match="empty"):
                parser.parse(str(test_file))

    def test_parser_error_is_importable(self) -> None:
        """ParserError is a proper Exception subclass."""
        from advanced_rag.ingestion.parser import ParserError

        assert issubclass(ParserError, Exception)


class TestMarkdownChunker:
    """Tests for MarkdownChunker heading-aware and token-overlap splitting."""

    def test_empty_text_returns_empty_list(self) -> None:
        """chunk() returns [] for empty or whitespace-only input."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        chunker = MarkdownChunker()
        assert chunker.chunk("", doc_id="doc.pdf") == []
        assert chunker.chunk("   \n  ", doc_id="doc.pdf") == []

    def test_no_headings_returns_single_chunk(self) -> None:
        """Plain text without headings produces exactly one chunk."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        chunker = MarkdownChunker()
        chunks = chunker.chunk("Some plain text content.", doc_id="doc.pdf")

        assert len(chunks) == 1
        assert "Some plain text content." in chunks[0].content

    def test_h1_heading_sets_heading_path(self) -> None:
        """A single H1 heading populates heading_path as '# Title'."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        text = "# Introduction\n\nThis is the intro content."
        chunker = MarkdownChunker()
        chunks = chunker.chunk(text, doc_id="doc.pdf")

        assert len(chunks) == 1
        assert chunks[0].metadata.heading_path == "# Introduction"

    def test_two_h1_headings_produce_two_chunks(self) -> None:
        """Two H1 sections each produce their own chunk."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        text = "# Section A\n\nContent A.\n\n# Section B\n\nContent B."
        chunker = MarkdownChunker()
        chunks = chunker.chunk(text, doc_id="doc.pdf")

        heading_paths = [c.metadata.heading_path for c in chunks]
        assert "# Section A" in heading_paths
        assert "# Section B" in heading_paths

    def test_h2_under_h1_builds_nested_heading_path(self) -> None:
        """H2 under H1 produces heading_path '# H1 > ## H2'."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        text = "# Introduction\n\n## Background\n\nBackground content here."
        chunker = MarkdownChunker()
        chunks = chunker.chunk(text, doc_id="doc.pdf")

        paths = [c.metadata.heading_path for c in chunks]
        assert "# Introduction > ## Background" in paths

    def test_chunk_metadata_doc_id_matches_arg(self) -> None:
        """Every chunk's metadata.doc_id equals the doc_id argument."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        chunker = MarkdownChunker()
        chunks = chunker.chunk("# Title\n\nContent.", doc_id="my_report.pdf")

        for chunk in chunks:
            assert chunk.metadata.doc_id == "my_report.pdf"

    def test_chunk_ids_are_valid_uuids(self) -> None:
        """Every chunk has a chunk_id that is a valid UUID string."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        chunker = MarkdownChunker()
        chunks = chunker.chunk("# A\n\nText.\n\n# B\n\nMore text.", doc_id="doc.pdf")

        for chunk in chunks:
            parsed = uuid.UUID(chunk.metadata.chunk_id)
            assert str(parsed) == chunk.metadata.chunk_id

    def test_chunk_ids_are_unique(self) -> None:
        """No two chunks share the same chunk_id."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        text = "# A\n\nText.\n\n# B\n\nMore.\n\n# C\n\nEven more."
        chunker = MarkdownChunker()
        chunks = chunker.chunk(text, doc_id="doc.pdf")

        ids = [c.metadata.chunk_id for c in chunks]
        assert len(ids) == len(set(ids))

    def test_token_count_is_positive_integer(self) -> None:
        """token_count in metadata is a positive integer."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        chunker = MarkdownChunker()
        chunks = chunker.chunk("# Title\n\nSome content words.", doc_id="doc.pdf")

        for chunk in chunks:
            assert isinstance(chunk.metadata.token_count, int)
            assert chunk.metadata.token_count > 0

    def test_content_type_defaults_to_raw(self) -> None:
        """Chunks produced by the chunker always have content_type='raw'."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        chunker = MarkdownChunker()
        chunks = chunker.chunk("# Title\n\nContent.", doc_id="doc.pdf")

        for chunk in chunks:
            assert chunk.metadata.content_type == "raw"

    def test_long_section_split_into_multiple_chunks(self) -> None:
        """A section exceeding max_tokens is split into multiple overlapping chunks."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        words = " ".join(f"word{i}" for i in range(10))
        text = f"# Section\n\n{words}"

        chunker = MarkdownChunker(max_tokens=5, overlap_tokens=2)
        chunks = chunker.chunk(text, doc_id="doc.pdf")

        assert len(chunks) > 1

    def test_overlap_tokens_appear_in_consecutive_chunks(self) -> None:
        """With overlap=2, the last 2 words of chunk N appear at the start of chunk N+1."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        words = [f"w{i}" for i in range(7)]
        text = "# S\n\n" + " ".join(words)

        chunker = MarkdownChunker(max_tokens=5, overlap_tokens=2)
        chunks = chunker.chunk(text, doc_id="doc.pdf")

        assert len(chunks) >= 2
        chunk0_words = chunks[0].content.split()
        chunk1_words = chunks[1].content.split()
        overlap = chunk0_words[-2:]
        assert chunk1_words[:2] == overlap

    def test_no_heading_path_for_content_before_any_heading(self) -> None:
        """Content that appears before any heading gets heading_path=None."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        text = (
            "Preamble content before any heading.\n\n# Section One\n\nSection content."
        )
        chunker = MarkdownChunker()
        chunks = chunker.chunk(text, doc_id="doc.pdf")

        paths = [c.metadata.heading_path for c in chunks]
        assert None in paths

    def test_chunk_returns_chunk_objects_with_content_attr(self) -> None:
        """Each returned item has .content (str) and .metadata attributes."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        chunker = MarkdownChunker()
        chunks = chunker.chunk("# Title\n\nBody text.", doc_id="doc.pdf")

        for chunk in chunks:
            assert isinstance(chunk.content, str)
            assert hasattr(chunk.metadata, "doc_id")
            assert hasattr(chunk.metadata, "chunk_id")

    def test_cjk_characters_counted_as_individual_tokens(self) -> None:
        """Each CJK character counts as one token, not the whole string as one word."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        # "这是测试" = 4 CJK characters → token_count should be 4, not 1
        chunker = MarkdownChunker()
        chunks = chunker.chunk("这是测试", doc_id="cjk_doc.txt")

        assert len(chunks) == 1
        assert chunks[0].metadata.token_count == 4

    def test_hash_inside_code_block_not_treated_as_heading(self) -> None:
        """A '#' comment line inside a ``` fence must not trigger a new section split."""
        from advanced_rag.ingestion.chunker import MarkdownChunker

        text = (
            "# Section One\n"
            "\n"
            "Intro text.\n"
            "\n"
            "```python\n"
            "# This is a Python comment, not a Markdown heading\n"
            "x = 42\n"
            "```\n"
            "\n"
            "Trailing text after code block."
        )
        chunker = MarkdownChunker()
        chunks = chunker.chunk(text, doc_id="doc.py")

        # All content belongs to '# Section One'; no spurious new section must appear.
        heading_paths = [c.metadata.heading_path for c in chunks]
        assert all(hp == "# Section One" for hp in heading_paths)


class TestLiteLLMEmbedder:
    """Tests for LiteLLMEmbedder wrapping litellm.embedding."""

    def _make_mock_response(self, vectors: list[list[float]]) -> Mock:
        """Build a fake litellm embedding response object."""
        response = Mock()
        response.data = [Mock(embedding=v) for v in vectors]
        return response

    def test_embed_returns_list_of_float_lists(self) -> None:
        """embed() returns list[list[float]] matching the number of input texts."""
        fake_vectors = [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]

        with patch("advanced_rag.ingestion.embedder.litellm.embedding") as mock_embed:
            mock_embed.return_value = self._make_mock_response(fake_vectors)
            from advanced_rag.config import RagConfig
            from advanced_rag.ingestion.embedder import LiteLLMEmbedder

            embedder = LiteLLMEmbedder(config=RagConfig(_env_file=None))
            result = embedder.embed(["text one", "text two"])

        assert result == fake_vectors

    def test_embed_calls_litellm_with_correct_model(self) -> None:
        """embed() passes the EMBEDDING_PROVIDER model string to litellm.embedding."""
        fake_vectors = [[0.1, 0.2]]

        with patch("advanced_rag.ingestion.embedder.litellm.embedding") as mock_embed:
            mock_embed.return_value = self._make_mock_response(fake_vectors)
            from advanced_rag.config import RagConfig
            from advanced_rag.ingestion.embedder import LiteLLMEmbedder

            config = RagConfig(
                _env_file=None, EMBEDDING_PROVIDER="gemini/text-embedding-004"
            )
            embedder = LiteLLMEmbedder(config=config)
            embedder.embed(["sample text"])

        mock_embed.assert_called_once()
        call_kwargs = mock_embed.call_args
        assert call_kwargs.kwargs.get("model") == "gemini/text-embedding-004" or (
            len(call_kwargs.args) > 0
            and call_kwargs.args[0] == "gemini/text-embedding-004"
        )

    def test_embed_passes_texts_as_input(self) -> None:
        """embed() passes the texts list as the 'input' argument to litellm.embedding."""
        texts = ["hello", "world"]

        with patch("advanced_rag.ingestion.embedder.litellm.embedding") as mock_embed:
            mock_embed.return_value = self._make_mock_response([[0.1], [0.2]])
            from advanced_rag.config import RagConfig
            from advanced_rag.ingestion.embedder import LiteLLMEmbedder

            embedder = LiteLLMEmbedder(config=RagConfig(_env_file=None))
            embedder.embed(texts)

        call_kwargs = mock_embed.call_args
        passed_input = call_kwargs.kwargs.get("input") or (
            call_kwargs.args[1] if len(call_kwargs.args) > 1 else None
        )
        assert passed_input == texts

    def test_embed_empty_list_returns_empty_list(self) -> None:
        """embed([]) returns [] without calling litellm."""
        with patch("advanced_rag.ingestion.embedder.litellm.embedding") as mock_embed:
            from advanced_rag.config import RagConfig
            from advanced_rag.ingestion.embedder import LiteLLMEmbedder

            embedder = LiteLLMEmbedder(config=RagConfig(_env_file=None))
            result = embedder.embed([])

        assert result == []
        mock_embed.assert_not_called()

    def test_embed_litellm_error_raises_embedding_error(self) -> None:
        """embed() wraps any litellm exception in EmbeddingError."""
        with patch("advanced_rag.ingestion.embedder.litellm.embedding") as mock_embed:
            mock_embed.side_effect = RuntimeError("API error")
            from advanced_rag.config import RagConfig
            from advanced_rag.ingestion.embedder import EmbeddingError, LiteLLMEmbedder

            embedder = LiteLLMEmbedder(config=RagConfig(_env_file=None))
            with pytest.raises(EmbeddingError):
                embedder.embed(["some text"])

    def test_embedding_error_is_importable(self) -> None:
        """EmbeddingError is a proper Exception subclass."""
        from advanced_rag.ingestion.embedder import EmbeddingError

        assert issubclass(EmbeddingError, Exception)

    def test_embed_batches_large_input_into_multiple_calls(self) -> None:
        """embed() splits inputs larger than 100 texts into multiple litellm calls."""
        n_texts = 150  # 2 batches: [0:100] + [100:150]
        texts = [f"text_{i}" for i in range(n_texts)]
        fake_vectors = [[float(i)] for i in range(n_texts)]

        with patch("advanced_rag.ingestion.embedder.litellm.embedding") as mock_embed:
            mock_embed.side_effect = [
                self._make_mock_response(fake_vectors[:100]),
                self._make_mock_response(fake_vectors[100:]),
            ]
            from advanced_rag.config import RagConfig
            from advanced_rag.ingestion.embedder import LiteLLMEmbedder

            embedder = LiteLLMEmbedder(config=RagConfig(_env_file=None))
            result = embedder.embed(texts)

        assert mock_embed.call_count == 2
        assert len(result) == n_texts
        assert result == fake_vectors

    def test_embed_single_text_returns_single_vector(self) -> None:
        """embed() with one text returns a list containing exactly one vector."""
        fake_vector = [0.1, 0.2, 0.3, 0.4]

        with patch("advanced_rag.ingestion.embedder.litellm.embedding") as mock_embed:
            mock_embed.return_value = self._make_mock_response([fake_vector])
            from advanced_rag.config import RagConfig
            from advanced_rag.ingestion.embedder import LiteLLMEmbedder

            embedder = LiteLLMEmbedder(config=RagConfig(_env_file=None))
            result = embedder.embed(["only one"])

        assert len(result) == 1
        assert result[0] == fake_vector
