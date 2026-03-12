"""
QA Engine
- Retrieves relevant chunks from FAISS
- Passes context + question to Flan-T5
- Returns answer + source chunks
- Bonus: Summarization and NER
"""

import logging
import re
from typing import List, Tuple, Optional

logger = logging.getLogger(__name__)

QA_MODEL_NAME = "google/flan-t5-base"          # lightweight, good for QA
SUMMARIZE_MODEL = "facebook/bart-large-cnn"    # for summarization
MAX_CONTEXT_CHARS = 1500
MAX_NEW_TOKENS = 256

_qa_pipeline = None
_summarize_pipeline = None
_ner_pipeline = None


# ──────────────────────────────────────────────
# Model Loaders (lazy)
# ──────────────────────────────────────────────

def get_qa_pipeline():
    global _qa_pipeline
    if _qa_pipeline is None:
        from transformers import pipeline
        logger.info(f"Loading QA model: {QA_MODEL_NAME}")
        _qa_pipeline = pipeline(
            "text2text-generation",
            model=QA_MODEL_NAME,
            max_new_tokens=MAX_NEW_TOKENS,
        )
    return _qa_pipeline


def get_summarize_pipeline():
    global _summarize_pipeline
    if _summarize_pipeline is None:
        from transformers import pipeline
        logger.info(f"Loading summarization model: {SUMMARIZE_MODEL}")
        _summarize_pipeline = pipeline(
            "summarization",
            model=SUMMARIZE_MODEL,
            max_length=256,
            min_length=40,
            do_sample=False,
        )
    return _summarize_pipeline


def get_ner_pipeline():
    global _ner_pipeline
    if _ner_pipeline is None:
        from transformers import pipeline
        logger.info("Loading NER model.")
        _ner_pipeline = pipeline(
            "ner",
            model="dbmdz/bert-large-cased-finetuned-conll03-english",
            aggregation_strategy="simple",
        )
    return _ner_pipeline


# ──────────────────────────────────────────────
# Answer a Question
# ──────────────────────────────────────────────

def answer_question(question: str, doc_id: Optional[str] = None) -> dict:
    """
    Full RAG pipeline:
    1. Retrieve relevant chunks from FAISS
    2. Build a prompt
    3. Call Flan-T5
    4. Return answer + source chunks
    """
    from app.embeddings import search_similar

    # 1. Retrieve
    raw_results = search_similar(question, top_k=6)
    if not raw_results:
        return {
            "answer": "No document has been uploaded yet. Please upload a document first.",
            "source_chunks": [],
        }

    # Filter by doc_id if given
    if doc_id:
        results = [r for r in raw_results if r["doc_id"] == doc_id]
        if not results:
            results = raw_results  # fallback to all
    else:
        results = raw_results

    # 2. Build context (limit chars)
    context_parts = []
    total = 0
    for chunk in results:
        if total + len(chunk["text"]) > MAX_CONTEXT_CHARS:
            break
        context_parts.append(chunk["text"])
        total += len(chunk["text"])

    context = "\n\n".join(context_parts)

    # 3. Build prompt
    prompt = (
        f"You are a helpful document assistant. "
        f"Answer the question using only the information in the context below.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )

    # 4. Call model
    try:
        pipe = get_qa_pipeline()
        output = pipe(prompt)[0]["generated_text"]
        answer = output.strip()
        if not answer:
            answer = "I could not find a clear answer in the document."
    except Exception as e:
        logger.error(f"QA model error: {e}")
        answer = f"Model error: {str(e)}"

    return {
        "answer": answer,
        "source_chunks": [{"text": r["text"], "score": r.get("score", 0)} for r in results[:3]],
    }


# ──────────────────────────────────────────────
# Summarization
# ──────────────────────────────────────────────

def summarize_document(text: str) -> str:
    """Summarize a full document text."""
    # Truncate input (BART has 1024 token limit)
    truncated = text[:3000]
    try:
        pipe = get_summarize_pipeline()
        result = pipe(truncated, truncation=True)[0]["summary_text"]
        return result.strip()
    except Exception as e:
        logger.error(f"Summarization error: {e}")
        # Fallback: return first 500 chars
        return text[:500] + "..."


# ──────────────────────────────────────────────
# Named Entity Recognition
# ──────────────────────────────────────────────

ENTITY_LABELS = {
    "ORG": "Organization / Company",
    "PER": "Person",
    "LOC": "Location",
    "MISC": "Miscellaneous",
}

def extract_entities(text: str) -> dict:
    """
    Extract named entities + regex-based financial/date patterns.
    Returns dict with categorized entities.
    """
    # 1. Transformer NER
    try:
        pipe = get_ner_pipeline()
        ner_results = pipe(text[:2000])
    except Exception as e:
        logger.warning(f"NER model error: {e}")
        ner_results = []

    entities: dict = {label: [] for label in ENTITY_LABELS.values()}
    seen = set()
    for ent in ner_results:
        label_key = ent.get("entity_group", "")
        label = ENTITY_LABELS.get(label_key)
        if label and ent["word"] not in seen:
            entities[label].append(ent["word"])
            seen.add(ent["word"])

    # 2. Regex patterns for financial / dates
    entities["Dates"] = _extract_dates(text)
    entities["Amounts"] = _extract_amounts(text)
    entities["Emails"] = _extract_emails(text)

    # Remove empty categories
    return {k: v for k, v in entities.items() if v}


def _extract_dates(text: str) -> List[str]:
    pattern = r"\b(?:\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|\w+ \d{1,2},? \d{4}|\d{4}-\d{2}-\d{2})\b"
    return list(set(re.findall(pattern, text)))[:10]


def _extract_amounts(text: str) -> List[str]:
    pattern = r"\$[\d,]+(?:\.\d{2})?|\b\d[\d,]*(?:\.\d{2})?\s*(?:USD|EUR|GBP|dollars?)\b"
    return list(set(re.findall(pattern, text, re.IGNORECASE)))[:10]


def _extract_emails(text: str) -> List[str]:
    pattern = r"[a-zA-Z0-9._%+\-]+@[a-zA-Z0-9.\-]+\.[a-zA-Z]{2,}"
    return list(set(re.findall(pattern, text)))[:5]
