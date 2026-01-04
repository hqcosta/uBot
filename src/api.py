from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import tempfile
import os
from pathlib import Path

from .models.llm import get_llm

from .database.vector_storage import get_vector_db

from .models.embeddings import get_embedding_model
from .ingestion.document import Document
from .ingestion.document_loaders import LoaderConfig, DocumentLoaderFactory
from .ingestion.document_chunkers import ChunkerConfig, ChunkerFactory

app = FastAPI(title="uBot")


class VectorDB:
    """Simple vector database wrapper"""
    def __init__(self):
        self.documents: List[Document] = []
        self.embeddings = []
        self.embedding_model = get_embedding_model()

    def add_documents(self, documents: List[Document]):
        if not documents:
            return

        texts = [doc.page_content for doc in documents]

        print(f"Generating embeddings for {len(documents)} documents...")
        new_embeddings = self.embedding_model.embed_documents(texts)

        self.documents.extend(documents)
        self.embeddings.extend(new_embeddings)

    def similarity_search(self, query: str, k: int = 3) -> List[Document]:
        """Simple keyword-based search (replace with actual vector search)"""

        results = []
        query_lower = query.lower()

        for doc in self.documents:
            if any(word in doc.page_content.lower() for word in query_lower.split()):
                results.append(doc)

        return results[:k]

    def as_retriever(self, search_kwargs: dict):
        """Return a retriever interface"""
        return Retriever(self, search_kwargs.get("k", 3))


class Retriever:
    """Retriever interface for the vector database"""
    def __init__(self, vector_db: VectorDB, k: int):
        self.vector_db = vector_db
        self.k = k

    def get_relevant_documents(self, query: str) -> List[Document]:
        return self.vector_db.similarity_search(query, self.k)

vector_db = get_vector_db()
llm = get_llm()
retriever = vector_db.as_retriever(search_kwargs={"k": 3})


class ChatRequest(BaseModel):
    question: str


class UploadConfig(BaseModel):
    chunk_size: int = 1000
    chunk_overlap: int = 200
    chunker_type: str = "recursive"


class ChatResponse(BaseModel):
    pergunta: str
    resposta: str
    contexto_usado: List[str]


@app.post("/upload/document")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    chunker_type: str = "recursive"
):
    try:
        if not file.filename:
            raise HTTPException(status_code=400, detail="Filename is required")

        suffix = Path(file.filename).suffix
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp_file:
            content = await file.read()
            tmp_file.write(content)
            tmp_path = tmp_file.name

        doc_type_map = {
            '.pdf': 'pdf',
            '.txt': 'text',
            '.csv': 'csv',
            '.md': 'markdown',
            '.markdown': 'markdown'
        }

        doc_type = doc_type_map.get(suffix.lower())
        if not doc_type:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported file type: {suffix}"
            )

        loader_config = LoaderConfig(
            document_type=doc_type,
            metadata={
                "filename": file.filename,
                "uploaded_by": "user"
            }
        )
        loader = DocumentLoaderFactory.create_loader(doc_type, loader_config)
        documents = loader.load(tmp_path)

        chunker_config = ChunkerConfig(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )
        chunker = ChunkerFactory.create_chunker(chunker_type, chunker_config)
        chunks = chunker.split_documents(documents)

        vector_db.add_documents(chunks)

        os.unlink(tmp_path)

        return {
            "message": "Document processed successfully",
            "filename": file.filename,
            "document_type": doc_type,
            "total_documents": len(documents),
            "total_chunks": len(chunks),
            "chunker_type": chunker_type
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/upload/documents/batch")
async def upload_documents_batch(
    files: List[UploadFile] = File(...),
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    chunker_type: str = "recursive"
):
    """
    Upload and process multiple documents at once
    """
    results = []

    for file in files:
        try:
            if not file.filename:
                results.append({
                    "filename": "unknown",
                    "status": "error",
                    "error": "Filename is required"
                })
                continue

            result = await upload_document(
                file=file,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                chunker_type=chunker_type
            )
            results.append({"filename": file.filename, "status": "success", "details": result})
        except Exception as e:
            results.append({
                "filename": file.filename or "unknown",
                "status": "error",
                "error": str(e)
            })

    return {"results": results}


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    try:
        relevant_docs = retriever.get_relevant_documents(request.question)

        if not relevant_docs:
            return ChatResponse(
                pergunta=request.question,
                resposta="Desculpe, não encontrei informações relevantes nos documentos carregados.",
                contexto_usado=[]
            )

        context = "\n\n".join([
            f"Documento {i+1} (de {doc.metadata.get('filename', 'desconhecido')}):\n{doc.page_content}"
            for i, doc in enumerate(relevant_docs)
        ])

        system_prompt = (
            "Você é um assistente técnico. Use os seguintes pedaços de contexto recuperado "
            "para responder à pergunta do usuário. Se não souber a resposta, diga que não sabe."
            "\n\n"
            f"Contexto:\n{context}"
        )

        full_prompt = f"{system_prompt}\n\nPergunta: {request.question}\n\nResposta:"

        answer = llm.generate(full_prompt)

        context_snippets = [doc.page_content[:200] + "..." for doc in relevant_docs]

        return ChatResponse(
            pergunta=request.question,
            resposta=answer,
            contexto_usado=context_snippets
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/database/stats")
async def get_database_stats():
    """
    Get statistics about the vector database
    """
    total_docs = len(vector_db.documents)

    doc_types = {}
    filenames = set()

    for doc in vector_db.documents:
        doc_type = doc.metadata.get('document_type', 'unknown')
        doc_types[doc_type] = doc_types.get(doc_type, 0) + 1

        if 'filename' in doc.metadata:
            filenames.add(doc.metadata['filename'])

    return {
        "total_chunks": total_docs,
        "total_files": len(filenames),
        "chunks_by_type": doc_types,
        "files": list(filenames)
    }


@app.delete("/database/clear")
async def clear_database():
    """
    Clear all documents from the vector database
    """
    vector_db.clear()

    return {"message": "Database cleared successfully"}


@app.get("/health")
async def health_check():
    """
    Health check endpoint
    """
    stats = vector_db.get_stats()
    return {
        "status": "healthy",
        "documents_loaded": stats["total_documents"],
        "embedding_dimension": stats["embedding_dimension"]
    }


@app.on_event("startup")
async def startup_event():
    print("=" * 60)
    print("RAG Assistant API Started!")
    print("=" * 60)
    print("\nEndpoints:")
    print("  POST /upload/document - Upload a single document")
    print("  POST /upload/documents/batch - Upload multiple documents")
    print("  POST /chat - Ask questions about uploaded documents")
    print("  GET /database/stats - Get database statistics")
    print("  DELETE /database/clear - Clear all documents")
    print("  GET /health - Health check")
    print("\nSupported file types: PDF, TXT, CSV, MD")
    print("Supported chunker types: character, recursive, sentence, paragraph, markdown, token")
    print("=" * 60)
