from dataclasses import dataclass
from typing import Callable, Optional, List, Any, Dict
from pathlib import Path
from abc import ABC, abstractmethod
import csv

from src.ingestion.document import Document


@dataclass
class LoaderConfig:
    """Configuration for document loaders"""
    document_type: str
    metadata: dict[str, Any]
    parser_function: Optional[Callable] = None
    encoding: str = 'utf-8'


class BaseDocumentLoader(ABC):
    """Abstract base class for all document loaders"""

    def __init__(self, config: LoaderConfig):
        self.config = config
        self.document_type = config.document_type
        self.metadata = config.metadata

    @abstractmethod
    def load(self, document_path: str) -> List[Document]:
        """Load documents from the given path"""
        pass

    def validate_path(self, document_path: str) -> Path:
        """Validate that the document path exists"""
        path = Path(document_path)
        if not path.exists():
            raise FileNotFoundError(f"Document not found: {document_path}")
        return path


class PDFLoader(BaseDocumentLoader):
    """Loader for PDF documents using pypdf"""

    def load(self, document_path: str) -> List[Document]:
        """Load PDF document using pypdf"""
        try:
            from pypdf import PdfReader
        except ImportError:
            raise ImportError(
                "pypdf is required for PDF loading. "
                "Install it with: pip install pypdf"
            )

        path = self.validate_path(document_path)

        try:
            reader = PdfReader(str(path))
            documents = []

            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()

                metadata = {
                    **self.metadata,
                    'document_type': self.document_type,
                    'source': str(path),
                    'page': page_num + 1,
                    'total_pages': len(reader.pages)
                }

                documents.append(Document(page_content=text, metadata=metadata))

            return documents
        except Exception as e:
            raise RuntimeError(f"Error loading PDF: {e}")


class TextLoader(BaseDocumentLoader):
    """Loader for plain text documents"""

    def load(self, document_path: str) -> List[Document]:
        """Load text document"""
        path = self.validate_path(document_path)

        try:
            with open(path, 'r', encoding=self.config.encoding) as f:
                content = f.read()

            metadata = {
                **self.metadata,
                'document_type': self.document_type,
                'source': str(path)
            }

            return [Document(page_content=content, metadata=metadata)]
        except Exception as e:
            raise RuntimeError(f"Error loading text file: {e}")


class CSVLoader(BaseDocumentLoader):
    """Loader for CSV documents"""

    def __init__(self, config: LoaderConfig, csv_args: Optional[dict] = None):
        super().__init__(config)
        self.csv_args = csv_args or {}

    def load(self, document_path: str) -> List[Document]:
        """Load CSV document - each row becomes a document"""
        path = self.validate_path(document_path)

        try:
            documents = []
            with open(path, 'r', encoding=self.config.encoding) as f:
                reader = csv.DictReader(f, **self.csv_args)

                for idx, row in enumerate(reader):
                    # Convert row to text
                    content = '\n'.join(f"{k}: {v}" for k, v in row.items())

                    metadata = {
                        **self.metadata,
                        'document_type': self.document_type,
                        'source': str(path),
                        'row': idx
                    }

                    documents.append(Document(page_content=content, metadata=metadata))

            return documents
        except Exception as e:
            raise RuntimeError(f"Error loading CSV file: {e}")


class MarkdownLoader(BaseDocumentLoader):
    """Loader for Markdown documents"""

    def load(self, document_path: str) -> List[Document]:
        """Load Markdown document"""
        path = self.validate_path(document_path)

        try:
            with open(path, 'r', encoding=self.config.encoding) as f:
                content = f.read()

            metadata = {
                **self.metadata,
                'document_type': self.document_type,
                'source': str(path),
                'format': 'markdown'
            }

            return [Document(page_content=content, metadata=metadata)]
        except Exception as e:
            raise RuntimeError(f"Error loading Markdown file: {e}")


class DocumentLoaderFactory:
    """Factory for creating document loaders"""

    _loaders = {
        'pdf': PDFLoader,
        'text': TextLoader,
        'txt': TextLoader,
        'csv': CSVLoader,
        'markdown': MarkdownLoader,
        'md': MarkdownLoader
    }

    @classmethod
    def create_loader(cls, document_type: str, config: LoaderConfig, **kwargs) -> BaseDocumentLoader:
        """Create a loader for the specified document type"""
        loader_class = cls._loaders.get(document_type.lower())

        if not loader_class:
            raise ValueError(f"Unsupported document type: {document_type}")

        return loader_class(config, **kwargs)

    @classmethod
    def register_loader(cls, document_type: str, loader_class: type):
        """Register a custom loader"""
        cls._loaders[document_type.lower()] = loader_class
