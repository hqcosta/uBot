from dataclasses import dataclass
from typing import List, Optional, Callable
from abc import ABC, abstractmethod
import re

# Import shared Document model
from src.ingestion.document import Document


@dataclass
class ChunkerConfig:
    """Configuration for text chunkers"""
    chunk_size: int = 1000
    chunk_overlap: int = 200
    separator: str = "\n\n"
    keep_separator: bool = False
    strip_whitespace: bool = True
    length_function: Optional[Callable[[str], int]] = None


class BaseChunker(ABC):
    """Abstract base class for all text chunkers"""

    def __init__(self, config: ChunkerConfig):
        self.config = config
        self.chunk_size = config.chunk_size
        self.chunk_overlap = config.chunk_overlap
        self.length_function = config.length_function or len

    @abstractmethod
    def split_text(self, text: str) -> List[str]:
        """Split text into chunks"""
        pass

    def split_documents(self, documents: List[Document]) -> List[Document]:
        """Split documents into chunks while preserving metadata"""
        chunked_docs = []

        for doc in documents:
            chunks = self.split_text(doc.page_content)

            for i, chunk in enumerate(chunks):
                metadata = doc.metadata.copy()
                metadata['chunk'] = i
                metadata['total_chunks'] = len(chunks)

                chunked_docs.append(Document(page_content=chunk, metadata=metadata))

        return chunked_docs

    def _merge_splits(self, splits: List[str], separator: str) -> List[str]:
        """Merge splits into chunks of appropriate size"""
        chunks = []
        current_chunk = []
        current_length = 0

        for split in splits:
            split_len = self.length_function(split)

            if current_length + split_len + len(separator) > self.chunk_size and current_chunk:
                # Save current chunk
                chunk = separator.join(current_chunk)
                if chunk:
                    chunks.append(chunk)

                # Start new chunk with overlap
                while current_length > self.chunk_overlap and len(current_chunk) > 1:
                    current_length -= self.length_function(current_chunk[0]) + len(separator)
                    current_chunk.pop(0)

                current_chunk = []
                current_length = 0

            current_chunk.append(split)
            current_length += split_len + (len(separator) if current_chunk else 0)

        # Add remaining chunk
        if current_chunk:
            chunks.append(separator.join(current_chunk))

        return chunks


class CharacterChunker(BaseChunker):
    """Split text by character count"""

    def split_text(self, text: str) -> List[str]:
        """Split text into chunks by character count"""
        if self.config.strip_whitespace:
            text = text.strip()

        chunks = []
        start = 0
        text_len = len(text)

        while start < text_len:
            end = start + self.chunk_size

            # If not at the end, try to break at a space
            if end < text_len:
                # Look back for a space
                space_idx = text.rfind(' ', start, end)
                if space_idx != -1 and space_idx > start:
                    end = space_idx

            chunk = text[start:end]
            if self.config.strip_whitespace:
                chunk = chunk.strip()

            if chunk:
                chunks.append(chunk)

            # Move start position accounting for overlap
            start = end - self.chunk_overlap if self.chunk_overlap > 0 else end

        return chunks


class RecursiveChunker(BaseChunker):
    """Split text recursively using multiple separators"""

    def __init__(self, config: ChunkerConfig, separators: Optional[List[str]] = None):
        super().__init__(config)
        self.separators = separators or ["\n\n", "\n", ". ", " ", ""]

    def split_text(self, text: str) -> List[str]:
        """Split text recursively using hierarchy of separators"""
        if self.config.strip_whitespace:
            text = text.strip()

        return self._split_text_recursive(text, self.separators)

    def _split_text_recursive(self, text: str, separators: List[str]) -> List[str]:
        """Recursively split text using separators"""
        final_chunks = []
        separator = separators[-1]
        new_separators = []

        for i, sep in enumerate(separators):
            if sep == "":
                separator = sep
                break

            if re.search(re.escape(sep), text):
                separator = sep
                new_separators = separators[i + 1:]
                break

        splits = text.split(separator) if separator else list(text)

        good_splits = []
        for split in splits:
            if self.length_function(split) < self.chunk_size:
                good_splits.append(split)
            else:
                if good_splits:
                    merged = self._merge_splits(good_splits, separator)
                    final_chunks.extend(merged)
                    good_splits = []

                if not new_separators:
                    final_chunks.append(split)
                else:
                    other_chunks = self._split_text_recursive(split, new_separators)
                    final_chunks.extend(other_chunks)

        if good_splits:
            merged = self._merge_splits(good_splits, separator)
            final_chunks.extend(merged)

        return final_chunks


class SentenceChunker(BaseChunker):
    """Split text by sentences"""

    def split_text(self, text: str) -> List[str]:
        """Split text into chunks by sentences"""
        if self.config.strip_whitespace:
            text = text.strip()

        # Split into sentences (simple regex)
        sentence_endings = r'[.!?]+[\s]+'
        sentences = re.split(sentence_endings, text)
        sentences = [s.strip() for s in sentences if s.strip()]

        return self._merge_splits(sentences, " ")


class ParagraphChunker(BaseChunker):
    """Split text by paragraphs"""

    def split_text(self, text: str) -> List[str]:
        """Split text into chunks by paragraphs"""
        if self.config.strip_whitespace:
            text = text.strip()

        # Split by double newlines (paragraphs)
        paragraphs = text.split("\n\n")
        paragraphs = [p.strip() for p in paragraphs if p.strip()]

        return self._merge_splits(paragraphs, "\n\n")


class MarkdownChunker(BaseChunker):
    """Split markdown text by headers"""

    def split_text(self, text: str) -> List[str]:
        """Split markdown text by headers"""
        if self.config.strip_whitespace:
            text = text.strip()

        # Split by markdown headers
        header_pattern = r'\n#{1,6}\s'
        splits = re.split(header_pattern, text)

        # Keep headers with their content
        headers = re.findall(header_pattern, text)

        sections = []
        for i, split in enumerate(splits):
            if i == 0:
                sections.append(split)
            elif i - 1 < len(headers):
                sections.append(headers[i - 1].strip() + "\n" + split)

        sections = [s.strip() for s in sections if s.strip()]

        return self._merge_splits(sections, "\n\n")


class TokenChunker(BaseChunker):
    """Split text by token count (requires tokenizer)"""

    def __init__(self, config: ChunkerConfig, tokenizer=None):
        super().__init__(config)

        if tokenizer is None:
            try:
                import tiktoken
                self.tokenizer = tiktoken.get_encoding("cl100k_base")
                self.encode = self.tokenizer.encode
                self.decode = self.tokenizer.decode
            except ImportError:
                raise ImportError(
                    "tiktoken is required for token-based chunking. "
                    "Install it with: pip install tiktoken"
                )
        else:
            self.tokenizer = tokenizer
            self.encode = tokenizer.encode
            self.decode = tokenizer.decode

    def split_text(self, text: str) -> List[str]:
        """Split text by token count"""
        tokens = self.encode(text)
        chunks = []

        start = 0
        while start < len(tokens):
            end = start + self.chunk_size
            chunk_tokens = tokens[start:end]
            chunk_text = self.decode(chunk_tokens)

            if self.config.strip_whitespace:
                chunk_text = chunk_text.strip()

            if chunk_text:
                chunks.append(chunk_text)

            start = end - self.chunk_overlap if self.chunk_overlap > 0 else end

        return chunks


class ChunkerFactory:
    """Factory for creating text chunkers"""

    _chunkers = {
        'character': CharacterChunker,
        'recursive': RecursiveChunker,
        'sentence': SentenceChunker,
        'paragraph': ParagraphChunker,
        'markdown': MarkdownChunker,
        'token': TokenChunker
    }

    @classmethod
    def create_chunker(cls, chunker_type: str, config: ChunkerConfig, **kwargs) -> BaseChunker:
        """Create a chunker for the specified type"""
        chunker_class = cls._chunkers.get(chunker_type.lower())

        if not chunker_class:
            raise ValueError(f"Unsupported chunker type: {chunker_type}")

        return chunker_class(config, **kwargs)

    @classmethod
    def register_chunker(cls, chunker_type: str, chunker_class: type):
        """Register a custom chunker"""
        cls._chunkers[chunker_type.lower()] = chunker_class
