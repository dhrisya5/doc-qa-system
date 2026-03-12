# DocuMind – Intelligent Document Understanding & QA System

> Upload any document (PDF, scanned image, or text) and ask natural language questions.  
> Powered by OCR, sentence-transformers, FAISS vector search, and Flan-T5.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

##  Architecture Overview

```
┌─────────────────────────────────────────────────────────┐
│                   USER (Browser)                        │
│              Streamlit Frontend :8501                   │
└────────────────────┬────────────────────────────────────┘
                     │  HTTP REST
┌────────────────────▼────────────────────────────────────┐
│              FastAPI Backend :8000                      │
│   /upload_document  /ask_question  /summarize           │
│   /entities         /documents                          │
└──────┬──────────┬──────────────────┬────────────────────┘
       │          │                  │
  ┌────▼───┐ ┌────▼────┐       ┌────▼────────────────┐
  │  OCR   │ │Chunking │       │    QA Engine         │
  │Engine  │ │LangChain│       │ (Flan-T5 + BART NER) │
  │Tessera-│ │TextSplit│       └────────────────────┬─┘
  │ct/PDF  │ └────┬────┘                            │
  └────┬───┘      │                           ┌─────▼──────┐
       │      ┌───▼───────────────────┐       │ Retrieved  │
       │      │  sentence-transformers │       │  Chunks    │
       │      │  all-MiniLM-L6-v2     │       └────────────┘
       │      └───────────┬───────────┘
       │                  │ Embeddings
       │              ┌───▼───────┐
       └─── text ────►│   FAISS   │
                      │  Vector   │
                      │  Database │
                      └───────────┘

---

## Project Structure

```
doc-qa-system/
│
├── app/
│   ├── __init__.py
│   ├── main.py          # FastAPI app + entry point
│   ├── api.py           # All REST endpoints
│   ├── qa_engine.py     # RAG pipeline (retrieval + Flan-T5)
│   ├── ocr_engine.py    # OCR: Tesseract, PDF, text extraction
│   ├── embeddings.py    # Chunking, sentence-transformers, FAISS
│   └── utils.py         # File handling, logging helpers
│
├── frontend/
│   └── streamlit_app.py # Interactive Streamlit UI
│
├── sample_docs/
│   ├── sample_invoice.txt
│   └── sample_contract.txt
│
├── models/              # (auto-populated on first run)
├── data/uploads/        # (auto-created)
├── vector_store/        # FAISS index files (auto-created)
│
├── requirements.txt
├── Dockerfile
├── docker-entrypoint.sh
└── README.md

MIT License – free to use, modify, and distribute.
