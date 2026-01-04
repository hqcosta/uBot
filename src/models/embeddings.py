from langchain_huggingface import HuggingFaceEmbeddings
from typing import List


def get_embedding_model(model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
    return HuggingFaceEmbeddings(model_name=model_name)


class EmbeddingService:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        self.model = HuggingFaceEmbeddings(model_name=model_name)
        self.model_name = model_name

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self.model.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        return self.model.embed_query(text)

    def batch_embed_documents(self, texts: List[str], batch_size: int = 32) -> List[List[float]]:
        embeddings = []

        for i in range(0, len(texts), batch_size):
            batch = texts[i:i + batch_size]
            batch_embeddings = self.model.embed_documents(batch)
            embeddings.extend(batch_embeddings)

        return embeddings


EMBEDDING_MODELS = {
    "mini": "sentence-transformers/all-MiniLM-L6-v2",
    "base": "sentence-transformers/all-mpnet-base-v2",
    "large": "sentence-transformers/all-roberta-large-v1",
    "multilingual": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2",
}


def get_embedding_service(model_type: str = "mini") -> EmbeddingService:
    """
    Get embedding service with specified model type

    Args:
        model_type: One of "mini", "base", "large", "multilingual"

    Returns:
        EmbeddingService instance
    """
    model_name = EMBEDDING_MODELS.get(model_type, EMBEDDING_MODELS["mini"])
    return EmbeddingService(model_name=model_name)
