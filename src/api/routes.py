from typing import List, Optional
from fastapi import APIRouter, HTTPException, UploadFile, File, Query, Form
from pydantic import BaseModel

from src.ingestion.loader import DocumentLoader
from src.chunking.chunker import TextChunker
from src.embeddings.embedder import get_embedding, MODEL_NAME
from src.vectordb.vector_store import VectorStore
from src.retrieval.retriever import Retriever
from src.llm.llm_client import LLMClient
from src.utils.helpers import sanitize_client_id, logger

router = APIRouter()
llm_client = LLMClient()
chunker = TextChunker()


# Pydantic Schemas
class TextIngestRequest(BaseModel):
    text: str
    source_name: Optional[str] = "manual_input"
    metadata: Optional[dict] = None


class QuestionRequest(BaseModel):
    question: str
    threshold: Optional[float] = None


class EmbedRequest(BaseModel):
    text: str


# ── File Upload & Ingestion Endpoints ────────────────────

@router.post("/api/ingest/files/{client_id}", tags=["Ingestion"])
async def ingest_files(client_id: str, files: List[UploadFile] = File(...)):
    """
    Upload one or multiple PDF or Text files to be embedded and stored in ChromaDB.
    """
    clean_id = sanitize_client_id(client_id)
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    total_chunks_indexed = 0
    file_summaries = []

    for file in files:
        filename = file.filename
        try:
            content = await file.read()
            # Step 1: Load/extract document text
            docs = DocumentLoader.load_file(content, filename)
            if not docs:
                file_summaries.append({"filename": filename, "status": "skipped", "reason": "empty content"})
                continue

            # Step 2: Chunk documents
            chunks = chunker.process_documents(docs)

            # Step 3 & 4: Embed & store in ChromaDB
            indexed_count = VectorStore.upsert_documents(clean_id, chunks)
            total_chunks_indexed += indexed_count

            file_summaries.append({
                "filename": filename,
                "status": "success",
                "extracted_pages": len(docs),
                "chunks_created": len(chunks)
            })

        except Exception as e:
            logger.error(f"Error processing file '{filename}': {e}")
            file_summaries.append({"filename": filename, "status": "error", "error": str(e)})

    return {
        "message": f"Successfully processed {len(files)} file(s).",
        "client_id": clean_id,
        "total_chunks_indexed": total_chunks_indexed,
        "file_details": file_summaries
    }


@router.post("/api/ingest/text/{client_id}", tags=["Ingestion"])
async def ingest_raw_text(client_id: str, body: TextIngestRequest):
    """
    Ingest raw text string directly into ChromaDB.
    """
    clean_id = sanitize_client_id(client_id)
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    raw_doc = [{
        "text": body.text.strip(),
        "metadata": {
            "source": body.source_name or "text_input",
            **(body.metadata or {})
        }
    }]

    chunks = chunker.process_documents(raw_doc)
    indexed_count = VectorStore.upsert_documents(clean_id, chunks)

    return {
        "message": "Text successfully indexed.",
        "client_id": clean_id,
        "chunks_indexed": indexed_count
    }


# ── RAG QA Endpoint ──────────────────────────────────────

@router.post("/api/rag/{client_id}", tags=["RAG Chain"])
async def rag_query(client_id: str, body: QuestionRequest):
    """
    Ask a question against a client's knowledge base. Retrieves chunks from ChromaDB and answers via LLM.
    """
    clean_id = sanitize_client_id(client_id)
    if not body.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = llm_client.generate_rag_response(
            question=body.question.strip(),
            client_id=clean_id,
            threshold=body.threshold
        )

        return {
            "client_id": clean_id,
            "question": body.question,
            "answer": result["answer"],
            "sources": result["sources"],
            "retrieved_count": result["retrieved_count"]
        }
    except Exception as e:
        logger.error(f"Error in RAG endpoint: {e}")
        raise HTTPException(status_code=500, detail=str(e))


# ── Knowledge Search & Management Endpoints ──────────────

@router.get("/api/knowledge/{client_id}", tags=["Knowledge Search"])
async def search_knowledge(
    client_id: str,
    q: str = Query(..., description="Search query string"),
    threshold: float = Query(0.6, ge=0.0, le=1.0, description="Minimum similarity threshold")
):
    """
    Perform semantic search in a client's knowledge base.
    """
    clean_id = sanitize_client_id(client_id)
    if not q.strip():
        raise HTTPException(status_code=400, detail="Search query cannot be empty.")

    results = Retriever.search(client_id=clean_id, query=q, threshold=threshold)

    return {
        "client_id": clean_id,
        "query": q,
        "threshold": threshold,
        "results_count": len(results),
        "results": results
    }


@router.get("/api/knowledge/{client_id}/stats", tags=["Knowledge Base"])
async def get_knowledge_stats(client_id: str):
    """
    Get document count and status of a client's knowledge collection.
    """
    clean_id = sanitize_client_id(client_id)
    return VectorStore.get_collection_stats(clean_id)


@router.delete("/api/knowledge/{client_id}", tags=["Knowledge Base"])
async def delete_knowledge(client_id: str):
    """
    Delete a client's entire knowledge base collection.
    """
    clean_id = sanitize_client_id(client_id)
    success = VectorStore.delete_client_knowledge(clean_id)
    if not success:
        raise HTTPException(status_code=404, detail="Collection not found or delete failed.")
    return {"message": f"Knowledge base for client '{clean_id}' deleted successfully."}


# ── Embedding Utility Endpoint ───────────────────────────

@router.post("/embed", tags=["Embedding"])
async def generate_text_embedding(body: EmbedRequest):
    """
    Generate 384-dim vector embedding for input text.
    """
    if not body.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")

    vector = get_embedding(body.text)
    return {
        "model": MODEL_NAME,
        "dimension": len(vector),
        "vector_sample": vector[:5],
        "full_vector": vector
    }
