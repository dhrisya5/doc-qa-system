"""
Main FastAPI Application Entry Point
Run: python app/main.py
"""

import logging
from pathlib import Path

import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api import router
from app.utils import setup_logging

setup_logging("INFO")
logger = logging.getLogger(__name__)

# Ensure required directories exist
for d in ["data/uploads", "vector_store", "models"]:
    Path(d).mkdir(parents=True, exist_ok=True)

app = FastAPI(
    title="Intelligent Document QA System",
    description=(
        "Upload PDFs, scanned images, or text files and ask natural language questions. "
        "Powered by OCR, sentence-transformers, FAISS, and Flan-T5."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api/v1")


@app.get("/")
async def root():
    return {
        "message": "Intelligent Document QA System",
        "docs": "/docs",
        "status": "running",
    }


if __name__ == "__main__":
    logger.info("Starting Intelligent Document QA System API...")
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=False,
        log_level="info",
    )
