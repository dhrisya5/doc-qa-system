"""
OCR Engine - Extracts text from PDFs, images, and text files.
Supports: Tesseract OCR (primary), PDF text extraction, plain text.
"""

import os
import logging
from pathlib import Path
from typing import Optional

logger = logging.getLogger(__name__)


def extract_text_from_file(file_path: str) -> str:
    """
    Main entry point. Detects file type and extracts text accordingly.
    Returns extracted text as a string.
    """
    path = Path(file_path)
    ext = path.suffix.lower()

    logger.info(f"Extracting text from: {path.name} (type: {ext})")

    if ext == ".pdf":
        return extract_from_pdf(file_path)
    elif ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"]:
        return extract_from_image(file_path)
    elif ext == ".txt":
        return extract_from_txt(file_path)
    else:
        raise ValueError(f"Unsupported file type: {ext}")


# ──────────────────────────────────────────────
# PDF Extraction
# ──────────────────────────────────────────────

def extract_from_pdf(file_path: str) -> str:
    """
    Extract text from a PDF file.
    1. Try pdfplumber (fast, good for digital PDFs).
    2. If result is empty, fall back to OCR on each page image.
    """
    text = _pdf_with_pdfplumber(file_path)

    if text.strip():
        logger.info("PDF text extracted via pdfplumber.")
        return text

    logger.info("pdfplumber returned empty text – falling back to OCR.")
    return _pdf_with_ocr(file_path)


def _pdf_with_pdfplumber(file_path: str) -> str:
    try:
        import pdfplumber
        pages_text = []
        with pdfplumber.open(file_path) as pdf:
            for i, page in enumerate(pdf.pages):
                page_text = page.extract_text() or ""
                pages_text.append(f"[Page {i + 1}]\n{page_text}")
        return "\n\n".join(pages_text)
    except Exception as e:
        logger.warning(f"pdfplumber failed: {e}")
        return ""


def _pdf_with_ocr(file_path: str) -> str:
    """Convert PDF pages to images then OCR each page."""
    try:
        import fitz  # PyMuPDF
        from PIL import Image
        import io

        doc = fitz.open(file_path)
        pages_text = []
        for i, page in enumerate(doc):
            pix = page.get_pixmap(dpi=200)
            img_bytes = pix.tobytes("png")
            img = Image.open(io.BytesIO(img_bytes))
            page_text = _tesseract_ocr(img)
            pages_text.append(f"[Page {i + 1}]\n{page_text}")
        doc.close()
        return "\n\n".join(pages_text)
    except Exception as e:
        logger.error(f"PDF OCR failed: {e}")
        return ""


# ──────────────────────────────────────────────
# Image Extraction
# ──────────────────────────────────────────────

def extract_from_image(file_path: str) -> str:
    """OCR an image file using Tesseract."""
    try:
        from PIL import Image
        img = Image.open(file_path)
        text = _tesseract_ocr(img)
        logger.info("Image OCR complete via Tesseract.")
        return text
    except Exception as e:
        logger.error(f"Image OCR failed: {e}")
        return ""


def _tesseract_ocr(image) -> str:
    """Run Tesseract on a PIL Image object."""
    try:
        import pytesseract
        from PIL import ImageEnhance, ImageFilter

        # Pre-process: sharpen + increase contrast
        image = image.convert("L")  # grayscale
        image = ImageEnhance.Contrast(image).enhance(2.0)
        image = image.filter(ImageFilter.SHARPEN)

        config = "--oem 3 --psm 6"
        text = pytesseract.image_to_string(image, config=config)
        return text.strip()
    except Exception as e:
        logger.error(f"Tesseract OCR failed: {e}")
        return ""


# ──────────────────────────────────────────────
# Plain Text
# ──────────────────────────────────────────────

def extract_from_txt(file_path: str) -> str:
    """Read plain text file with encoding detection."""
    encodings = ["utf-8", "utf-8-sig", "latin-1", "cp1252"]
    for enc in encodings:
        try:
            with open(file_path, "r", encoding=enc) as f:
                text = f.read()
            logger.info(f"Text file read with encoding: {enc}")
            return text
        except UnicodeDecodeError:
            continue
    raise ValueError(f"Cannot decode text file: {file_path}")


# ──────────────────────────────────────────────
# Utility
# ──────────────────────────────────────────────

def detect_file_type(file_path: str) -> str:
    ext = Path(file_path).suffix.lower()
    if ext == ".pdf":
        return "pdf"
    elif ext in [".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".tif", ".webp"]:
        return "image"
    elif ext == ".txt":
        return "text"
    return "unknown"
