"""
Streamlit Frontend - Intelligent Document QA System
Run: streamlit run frontend/streamlit_app.py
"""

import sys
import time
import json
import requests
import streamlit as st
from pathlib import Path

# ──────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────

API_BASE = "http://localhost:8000/api/v1"

st.set_page_config(
    page_title="DocuMind – Intelligent Document QA",
    page_icon="📄",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────
# Custom CSS
# ──────────────────────────────────────────────

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem;
        border-radius: 12px;
        text-align: center;
        margin-bottom: 2rem;
        color: white;
    }
    .main-header h1 { color: white; font-size: 2.2rem; margin-bottom: 0.3rem; }
    .main-header p { color: rgba(255,255,255,0.85); font-size: 1.1rem; }

    .answer-box {
        background: #f0f7ff;
        border-left: 5px solid #667eea;
        border-radius: 8px;
        padding: 1.2rem 1.5rem;
        margin: 1rem 0;
        font-size: 1.1rem;
        color: #1a1a2e;
    }
    .chunk-box {
        background: #fafafa;
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 0.8rem 1rem;
        margin: 0.5rem 0;
        font-size: 0.88rem;
        color: #444;
    }
    .entity-tag {
        display: inline-block;
        background: #e8f0fe;
        color: #1967d2;
        border-radius: 4px;
        padding: 2px 8px;
        margin: 2px;
        font-size: 0.85rem;
    }
    .entity-tag.green  { background: #e6f4ea; color: #137333; }
    .entity-tag.orange { background: #fef3e2; color: #b45309; }
    .entity-tag.red    { background: #fce8e6; color: #c5221f; }

    .metric-card {
        background: white;
        border: 1px solid #e0e0e0;
        border-radius: 10px;
        padding: 1rem;
        text-align: center;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06);
    }
    .stButton > button {
        border-radius: 8px;
        font-weight: 600;
    }
    .success-banner {
        background: #e6f4ea;
        border-left: 4px solid #34a853;
        padding: 0.8rem 1.2rem;
        border-radius: 6px;
        color: #137333;
    }
</style>
""", unsafe_allow_html=True)


# ──────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────

def api_health() -> bool:
    try:
        r = requests.get(f"{API_BASE}/health", timeout=3)
        return r.status_code == 200
    except Exception:
        return False


def upload_file(file_bytes: bytes, filename: str) -> dict:
    r = requests.post(
        f"{API_BASE}/upload_document",
        files={"file": (filename, file_bytes)},
        timeout=120,
    )
    r.raise_for_status()
    return r.json()


def ask_question(question: str, doc_id: str = None) -> dict:
    payload = {"question": question}
    if doc_id:
        payload["doc_id"] = doc_id
    r = requests.post(f"{API_BASE}/ask_question", json=payload, timeout=120)
    r.raise_for_status()
    return r.json()


def summarize_doc(doc_id: str) -> str:
    r = requests.post(f"{API_BASE}/summarize", data={"doc_id": doc_id}, timeout=120)
    r.raise_for_status()
    return r.json().get("summary", "")


def get_entities(doc_id: str) -> dict:
    r = requests.get(f"{API_BASE}/entities/{doc_id}", timeout=60)
    r.raise_for_status()
    return r.json().get("entities", {})


def list_documents() -> dict:
    r = requests.get(f"{API_BASE}/documents", timeout=10)
    r.raise_for_status()
    return r.json()


ENTITY_COLORS = {
    "Organization / Company": "green",
    "Person": "blue",
    "Amounts": "orange",
    "Dates": "orange",
    "Emails": "red",
    "Location": "blue",
}

def render_entity_tags(entities: dict):
    for category, items in entities.items():
        if not items:
            continue
        color = ENTITY_COLORS.get(category, "blue")
        st.markdown(f"**{category}**")
        tags_html = " ".join(
            f'<span class="entity-tag {color}">{item}</span>'
            for item in items
        )
        st.markdown(tags_html, unsafe_allow_html=True)
        st.markdown("")


# ──────────────────────────────────────────────
# Session State Init
# ──────────────────────────────────────────────

if "doc_id" not in st.session_state:
    st.session_state.doc_id = None
if "filename" not in st.session_state:
    st.session_state.filename = None
if "qa_history" not in st.session_state:
    st.session_state.qa_history = []
if "summary" not in st.session_state:
    st.session_state.summary = None
if "entities" not in st.session_state:
    st.session_state.entities = None


# ──────────────────────────────────────────────
# Header
# ──────────────────────────────────────────────

st.markdown("""
<div class="main-header">
    <h1>📄 DocuMind</h1>
    <p>Intelligent Document Understanding & Question Answering</p>
</div>
""", unsafe_allow_html=True)

# API status badge
if api_health():
    st.success("✅ API Server Connected", icon="🟢")
else:
    st.error(
        "❌ Cannot reach API server at http://localhost:8000  \n"
        "Start the backend first: `python app/main.py`",
        icon="🔴",
    )
    st.stop()


# ──────────────────────────────────────────────
# Sidebar – Document Management
# ──────────────────────────────────────────────

with st.sidebar:
    st.markdown("## 📁 Document Management")

    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "jpg", "jpeg", "png", "bmp", "tiff", "txt"],
        help="Supported: PDF, Images (JPG/PNG/BMP/TIFF), Text files",
    )

    if uploaded_file:
        if st.button("🚀 Process Document", use_container_width=True, type="primary"):
            with st.spinner(f"Processing '{uploaded_file.name}'..."):
                try:
                    result = upload_file(uploaded_file.read(), uploaded_file.name)
                    st.session_state.doc_id = result["doc_id"]
                    st.session_state.filename = result["filename"]
                    st.session_state.qa_history = []
                    st.session_state.summary = None
                    st.session_state.entities = None
                    st.success(f"✅ Processed! {result['num_chunks']} chunks indexed.")
                    with st.expander("📝 Text Preview"):
                        st.write(result["text_preview"])
                except Exception as e:
                    st.error(f"Upload failed: {e}")

    st.divider()

    # Current document info
    if st.session_state.doc_id:
        st.markdown("### 📌 Active Document")
        st.info(f"**{st.session_state.filename}**  \n`{st.session_state.doc_id}`")

        if st.button("🗑️ Clear Active Document", use_container_width=True):
            st.session_state.doc_id = None
            st.session_state.filename = None
            st.session_state.qa_history = []
            st.session_state.summary = None
            st.session_state.entities = None
            st.rerun()

    st.divider()

    # Index stats
    st.markdown("### 📊 Index Statistics")
    try:
        stats = list_documents()
        col1, col2 = st.columns(2)
        col1.metric("Vectors", stats.get("total_vectors", 0))
        col2.metric("Chunks", stats.get("total_chunks", 0))
        docs = stats.get("documents", [])
        if docs:
            st.markdown(f"**{len(docs)} document(s) indexed**")
    except Exception:
        st.warning("Could not fetch stats.")

    st.divider()

    # Sample questions
    st.markdown("### 💡 Sample Questions")
    sample_qs = [
        "What is the invoice total?",
        "Who is the vendor or supplier?",
        "What are the payment terms?",
        "Summarize the main points",
        "What is the contract date?",
        "Who are the parties involved?",
    ]
    for q in sample_qs:
        if st.button(q, use_container_width=True, key=f"sq_{q[:15]}"):
            st.session_state["prefill_question"] = q
            st.rerun()


# ──────────────────────────────────────────────
# Main Area – Tabs
# ──────────────────────────────────────────────

tab_qa, tab_summary, tab_entities, tab_history = st.tabs([
    "💬 Ask Questions",
    "📋 Summarize",
    "🏷️ Entities",
    "🕓 History",
])


# ── Tab 1: Q&A ──────────────────────────────────
with tab_qa:
    st.markdown("### Ask a Question About Your Document")

    if not st.session_state.doc_id:
        st.info("👆 Upload and process a document in the sidebar to get started.")
    else:
        st.markdown(f"Answering from: **{st.session_state.filename}**")

    prefill = st.session_state.pop("prefill_question", "")
    question = st.text_input(
        "Your question:",
        value=prefill,
        placeholder="e.g. What is the invoice total?",
        key="qa_input",
    )

    col_ask, col_clear = st.columns([2, 1])
    ask_btn = col_ask.button("🔍 Get Answer", type="primary", use_container_width=True)
    clear_btn = col_clear.button("🧹 Clear History", use_container_width=True)

    if clear_btn:
        st.session_state.qa_history = []
        st.rerun()

    if ask_btn and question.strip():
        with st.spinner("Thinking..."):
            try:
                result = ask_question(question, st.session_state.doc_id)
                st.session_state.qa_history.insert(0, {
                    "q": question,
                    "a": result["answer"],
                    "chunks": result.get("source_chunks", []),
                })
            except Exception as e:
                st.error(f"Error: {e}")

    # Display most recent answer prominently
    if st.session_state.qa_history:
        latest = st.session_state.qa_history[0]
        st.markdown(f"**Q: {latest['q']}**")
        st.markdown(
            f'<div class="answer-box">💡 {latest["a"]}</div>',
            unsafe_allow_html=True,
        )

        if latest["chunks"]:
            with st.expander(f"📎 Source Chunks ({len(latest['chunks'])} retrieved)", expanded=False):
                for i, chunk in enumerate(latest["chunks"], 1):
                    score_pct = max(0, 100 - int(chunk.get("score", 0) * 10))
                    st.markdown(
                        f'<div class="chunk-box">'
                        f'<strong>Chunk {i}</strong> &nbsp;'
                        f'<small>relevance ~{score_pct}%</small><br><br>'
                        f'{chunk["text"]}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )


# ── Tab 2: Summarize ────────────────────────────
with tab_summary:
    st.markdown("### Document Summary")

    if not st.session_state.doc_id:
        st.info("Upload a document first.")
    else:
        if st.button("📋 Generate Summary", type="primary"):
            with st.spinner("Summarizing document (this may take 20–60 seconds)..."):
                try:
                    summary = summarize_doc(st.session_state.doc_id)
                    st.session_state.summary = summary
                except Exception as e:
                    st.error(f"Error: {e}")

        if st.session_state.summary:
            st.markdown("#### Summary")
            st.markdown(
                f'<div class="answer-box">{st.session_state.summary}</div>',
                unsafe_allow_html=True,
            )
            st.download_button(
                "⬇️ Download Summary",
                data=st.session_state.summary,
                file_name=f"summary_{st.session_state.doc_id}.txt",
                mime="text/plain",
            )


# ── Tab 3: Entities ─────────────────────────────
with tab_entities:
    st.markdown("### Extracted Entities")

    if not st.session_state.doc_id:
        st.info("Upload a document first.")
    else:
        if st.button("🏷️ Extract Entities", type="primary"):
            with st.spinner("Extracting entities..."):
                try:
                    ents = get_entities(st.session_state.doc_id)
                    st.session_state.entities = ents
                except Exception as e:
                    st.error(f"Error: {e}")

        if st.session_state.entities:
            if not st.session_state.entities:
                st.warning("No entities found.")
            else:
                render_entity_tags(st.session_state.entities)
                st.download_button(
                    "⬇️ Download Entities (JSON)",
                    data=json.dumps(st.session_state.entities, indent=2),
                    file_name=f"entities_{st.session_state.doc_id}.json",
                    mime="application/json",
                )


# ── Tab 4: History ──────────────────────────────
with tab_history:
    st.markdown("### Question & Answer History")

    if not st.session_state.qa_history:
        st.info("No questions asked yet.")
    else:
        st.markdown(f"**{len(st.session_state.qa_history)} question(s)**")
        for i, item in enumerate(st.session_state.qa_history, 1):
            with st.expander(f"Q{i}: {item['q'][:80]}...", expanded=(i == 1)):
                st.markdown(f"**Question:** {item['q']}")
                st.markdown(
                    f'<div class="answer-box">{item["a"]}</div>',
                    unsafe_allow_html=True,
                )

        if st.button("Export History as JSON"):
            history_json = json.dumps(st.session_state.qa_history, indent=2)
            st.download_button(
                "⬇️ Download",
                data=history_json,
                file_name="qa_history.json",
                mime="application/json",
            )

# ──────────────────────────────────────────────
# Footer
# ──────────────────────────────────────────────

st.markdown("---")
st.markdown(
    "<center><small>DocuMind v1.0 · Powered by Flan-T5, sentence-transformers, FAISS & Tesseract OCR</small></center>",
    unsafe_allow_html=True,
)
