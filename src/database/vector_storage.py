from typing import List
import math
from src.ingestion.document import Document
from src.models.embeddings import get_embedding_model


class VectorStore:
    def __init__(self):
        self.documents: List[Document] = []
        self.embeddings: List[List[float]] = []
        self.embedding_model = get_embedding_model()

    def add_documents(self, documents: List[Document]):
        if not documents:
            return

        texts = [doc.page_content for doc in documents]

        new_embeddings = self.embedding_model.embed_documents(texts)

        self.documents.extend(documents)
        self.embeddings.extend(new_embeddings)

        print(f"Added {len(documents)} documents to vector store. Total: {len(self.documents)}")

    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        if not self.documents:
            return []

        query_embedding = self.embedding_model.embed_query(query)

        similarities = []
        for i, doc_embedding in enumerate(self.embeddings):
            similarity = self._cosine_similarity(query_embedding, doc_embedding)
            similarities.append((similarity, i))

        similarities.sort(reverse=True, key=lambda x: x[0])

        top_k_indices = [idx for _, idx in similarities[:k]]

        return [self.documents[idx] for idx in top_k_indices]

    def _cosine_similarity(self, vec1: List[float], vec2: List[float]) -> float:

        dot_product = sum(a * b for a, b in zip(vec1, vec2))

        magnitude1 = math.sqrt(sum(a * a for a in vec1))
        magnitude2 = math.sqrt(sum(b * b for b in vec2))

        if magnitude1 == 0 or magnitude2 == 0:
            return 0.0

        return dot_product / (magnitude1 * magnitude2)

    def as_retriever(self, search_kwargs: dict = None): # type: ignore
        if search_kwargs is None:
            search_kwargs = {}

        k = search_kwargs.get("k", 3)
        return Retriever(self, k)

    def clear(self):
        self.documents.clear()
        self.embeddings.clear()
        print("Vector store cleared")

    def get_stats(self) -> dict:
        doc_types = {}
        filenames = set()

        for doc in self.documents:
            doc_type = doc.metadata.get('document_type', 'unknown')
            doc_types[doc_type] = doc_types.get(doc_type, 0) + 1

            if 'filename' in doc.metadata:
                filenames.add(doc.metadata['filename'])

        return {
            "total_documents": len(self.documents),
            "total_embeddings": len(self.embeddings),
            "total_files": len(filenames),
            "documents_by_type": doc_types,
            "files": list(filenames),
            "embedding_dimension": len(self.embeddings[0]) if self.embeddings else 0
        }


class Retriever:

    def __init__(self, vector_store: VectorStore, k: int = 3):
        self.vector_store = vector_store
        self.k = k

    def get_relevant_documents(self, query: str) -> List[Document]:
        return self.vector_store.similarity_search(query, self.k)

    def invoke(self, query: str) -> List[Document]:
        return self.get_relevant_documents(query)


def get_vector_db() -> VectorStore:
    return VectorStore()
