"""
FastAPI API Routes
Endpoints:
  POST /upload_document  - Upload & process a document
  POST /ask_question     - Ask a question about a document
  POST /summarize        - Summarize a document
  GET  /entities/{doc_id} - Extract named entities
  GET  /documents        - List indexed documents
  DELETE /documents/{doc_id} - Remove a document
  GET  /health           - Health check
"""

import logging
from typing import Optional

from fastapi import APIRouter, UploadFile, File, HTTPException, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.ocr_engine import extract_text_from_file
from app.embeddings import add_document, search_similar, get_index_stats, clear_index
from app.qa_engine import answer_question, summarize_document, extract_entities
from app.utils import save_uploaded_file, get_file_path, format_file_size

logger = logging.getLogger(__name__)
router = APIRouter()


# ──────────────────────────────────────────────
# Request / Response Models
# ──────────────────────────────────────────────

class QuestionRequest(BaseModel):
    question: str
    doc_id: Optional[str] = None
    top_k: int = 5


class AnswerResponse(BaseModel):
    answer: str
    doc_id: Optional[str]
    question: str
    source_chunks: list


class UploadResponse(BaseModel):
    doc_id: str
    filename: str
    num_chunks: int
    text_preview: str
    file_size: str
    message: str


# ──────────────────────────────────────────────
# Endpoints
# ──────────────────────────────────────────────

@router.get("/health")
async def health_check():
    return {"status": "ok", "message": "Document QA System is running"}


@router.post("/upload_document", response_model=UploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """
    Upload a PDF, image, or text file.
    Extracts text via OCR/parsing, chunks it, embeds it, stores in FAISS.
    """
    try:
        file_bytes = await file.read()
        if not file_bytes:
            raise HTTPException(status_code=400, detail="Empty file received.")

        # Save to disk
        file_path, doc_id = save_uploaded_file(file_bytes, file.filename)
        file_size = format_file_size(len(file_bytes))
        logger.info(f"Upload received: {file.filename} ({file_size})")

        # Extract text
        extracted_text = extract_text_from_file(file_path)
        if not extracted_text.strip():
            raise HTTPException(
                status_code=422,
                detail="Could not extract any text from the document. "
                       "For scanned PDFs, ensure the image quality is sufficient.",
            )

        # Add to vector store
        num_chunks = add_document(doc_id, extracted_text)

        preview = extracted_text[:300].replace("\n", " ").strip()

        return UploadResponse(
            doc_id=doc_id,
            filename=file.filename,
            num_chunks=num_chunks,
            text_preview=preview,
            file_size=file_size,
            message=f"Document processed successfully into {num_chunks} chunks.",
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Upload failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/ask_question", response_model=AnswerResponse)
async def ask_question(request: QuestionRequest):
    """
    Answer a natural language question using RAG pipeline.
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        result = answer_question(request.question, doc_id=request.doc_id)
        return AnswerResponse(
            answer=result["answer"],
            doc_id=request.doc_id,
            question=request.question,
            source_chunks=result["source_chunks"],
        )
    except Exception as e:
        logger.exception("QA failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/summarize")
async def summarize(doc_id: str = Form(...)):
    """Summarize the full document."""
    try:
        stats = get_index_stats()
        if doc_id not in stats["documents"]:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

        # Reconstruct full text from chunks (FAISS metadata)
        from app.embeddings import _chunk_store, _load_index
        _load_index()
        chunks = [c["text"] for c in _chunk_store if c["doc_id"] == doc_id]
        full_text = " ".join(chunks)
        summary = summarize_document(full_text)

        return {"doc_id": doc_id, "summary": summary}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Summarization failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/entities/{doc_id}")
async def get_entities(doc_id: str):
    """Extract named entities (ORG, PER, dates, amounts) from a document."""
    try:
        from app.embeddings import _chunk_store, _load_index
        _load_index()
        chunks = [c["text"] for c in _chunk_store if c["doc_id"] == doc_id]
        if not chunks:
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")

        full_text = " ".join(chunks)
        entities = extract_entities(full_text)
        return {"doc_id": doc_id, "entities": entities}
    except HTTPException:
        raise
    except Exception as e:
        logger.exception("Entity extraction failed")
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/documents")
async def list_documents():
    """List all indexed documents."""
    try:
        stats = get_index_stats()
        return stats
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.delete("/documents/{doc_id}")
async def delete_document(doc_id: str):
    """Remove a document from the vector index."""
    try:
        from app.embeddings import _rebuild_index_without, _save_index, _chunk_store, _load_index
        _load_index()
        if not any(c["doc_id"] == doc_id for c in _chunk_store):
            raise HTTPException(status_code=404, detail=f"Document '{doc_id}' not found.")
        _rebuild_index_without(doc_id)
        _save_index()
        return {"message": f"Document '{doc_id}' removed from index."}
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
