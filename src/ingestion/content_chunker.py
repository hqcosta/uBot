from dataclasses import dataclass
import re
from typing import List

@dataclass
class TextChunk:
    """Represents a chunk of text with metadata."""
    content: str
    chunk_id: int
    source_file: str
    page_numbers: List[int]
    char_count: int
    token_estimate: int

    def __str__(self):
        pages = f"{min(self.page_numbers)}-{max(self.page_numbers)}" if len(self.page_numbers) > 1 else str(self.page_numbers[0])
        return f"Chunk {self.chunk_id} | {self.source_file} | Pages {pages} | {self.token_estimate} tokens"

class TextChunker:
    """Chunk text intelligently for AI processing."""

    def __init__(self, chunk_size: int = 1000, overlap: int = 200):
        """
        Initialize chunker.

        Args:
            chunk_size: Target size in tokens (approximate using char/4)
            overlap: Number of tokens to overlap between chunks
        """
        self.chunk_size = chunk_size * 4
        self.overlap = overlap * 4

    def chunk_text(self, text: str, filename: str, page_numbers: List[int]) -> List[TextChunk]:
        """
        Chunk text intelligently at paragraph boundaries.

        Args:
            text: Cleaned text to chunk
            filename: Source filename
            page_numbers: List of page numbers this text comes from

        Returns:
            List of TextChunk objects
        """
        if not text.strip():
            return []

        paragraphs = self._split_into_paragraphs(text)
        chunks = []
        current_chunk = []
        current_size = 0
        chunk_id = 1

        for para in paragraphs:
            para_size = len(para)

            if para_size > self.chunk_size:
                if current_chunk:
                    chunks.append(self._create_chunk(
                        '\n\n'.join(current_chunk),
                        chunk_id,
                        filename,
                        page_numbers
                    ))
                    chunk_id += 1
                    current_chunk = []
                    current_size = 0

                sub_chunks = self._split_large_paragraph(para)
                for sub_chunk in sub_chunks:
                    chunks.append(self._create_chunk(
                        sub_chunk,
                        chunk_id,
                        filename,
                        page_numbers
                    ))
                    chunk_id += 1
                continue

            if current_size + para_size > self.chunk_size and current_chunk:
                chunk_text = '\n\n'.join(current_chunk)
                chunks.append(self._create_chunk(
                    chunk_text,
                    chunk_id,
                    filename,
                    page_numbers
                ))
                chunk_id += 1

                overlap_text = self._get_overlap(chunk_text)
                current_chunk = [overlap_text, para] if overlap_text else [para]
                current_size = len(overlap_text) + para_size if overlap_text else para_size
            else:
                current_chunk.append(para)
                current_size += para_size

        if current_chunk:
            chunks.append(self._create_chunk(
                '\n\n'.join(current_chunk),
                chunk_id,
                filename,
                page_numbers
            ))

        return chunks

    def _split_into_paragraphs(self, text: str) -> List[str]:
        """Split text into paragraphs."""
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        return paragraphs

    def _split_large_paragraph(self, paragraph: str) -> List[str]:
        """Split a large paragraph into smaller chunks by sentences."""
        sentences = re.split(r'([.!?]+\s+)', paragraph)

        chunks = []
        current = ""

        for i in range(0, len(sentences), 2):
            sentence = sentences[i]
            punctuation = sentences[i + 1] if i + 1 < len(sentences) else ""
            full_sentence = sentence + punctuation

            if len(current) + len(full_sentence) > self.chunk_size and current:
                chunks.append(current.strip())
                current = full_sentence
            else:
                current += full_sentence

        if current:
            chunks.append(current.strip())

        return chunks

    def _get_overlap(self, text: str) -> str:
        """Get overlap text from the end of a chunk."""
        if len(text) <= self.overlap:
            return text

        overlap_text = text[-self.overlap:]

        sentence_start = overlap_text.find('. ')
        if sentence_start != -1:
            return overlap_text[sentence_start + 2:]

        space_pos = overlap_text.find(' ')
        if space_pos != -1:
            return overlap_text[space_pos + 1:]

        return overlap_text

    def _create_chunk(self, text: str, chunk_id: int, filename: str, page_numbers: List[int]) -> TextChunk:
        """Create a TextChunk object."""
        char_count = len(text)
        token_estimate = char_count // 4

        return TextChunk(
            content=text,
            chunk_id=chunk_id,
            source_file=filename,
            page_numbers=page_numbers,
            char_count=char_count,
            token_estimate=token_estimate
        )
