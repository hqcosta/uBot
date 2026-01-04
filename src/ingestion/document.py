from dataclasses import dataclass
from typing import Dict, Any

@dataclass
class Document:
    """Shared document class for storing content and metadata"""
    page_content: str
    metadata: Dict[str, Any]

    def __post_init__(self):
        """Ensure metadata is always a dict"""
        if self.metadata is None:
            self.metadata = {}
