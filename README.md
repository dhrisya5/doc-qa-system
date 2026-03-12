# 📄 DocuMind – Intelligent Document Understanding & QA System

> Upload any document (PDF, scanned image, or text) and ask natural language questions.  
> Powered by OCR, sentence-transformers, FAISS vector search, and Flan-T5.

![Python](https://img.shields.io/badge/Python-3.10+-blue)
![FastAPI](https://img.shields.io/badge/FastAPI-0.111-green)
![Streamlit](https://img.shields.io/badge/Streamlit-1.35-red)
![License](https://img.shields.io/badge/License-MIT-yellow)

---

## 🧠 Architecture Overview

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
```

## ✨ Features

| Feature | Description |
|---|---|
| 📤 **Document Upload** | PDF, JPG, PNG, BMP, TIFF, TXT |
| 🔍 **OCR Processing** | Tesseract OCR with pre-processing for scanned docs |
| 🧩 **Smart Chunking** | LangChain RecursiveCharacterTextSplitter |
| 🔢 **Vector Embeddings** | sentence-transformers/all-MiniLM-L6-v2 |
| 🗃️ **Vector Search** | FAISS IndexFlatL2 |
| 💬 **Question Answering** | Flan-T5 with RAG pipeline |
| 📋 **Summarization** | BART-large-CNN |
| 🏷️ **Entity Extraction** | BERT NER + regex for dates/amounts/emails |
| 🌐 **REST API** | FastAPI with Swagger docs at /docs |
| 🎨 **Interactive UI** | Streamlit dashboard |
| 🐳 **Docker** | Single-container deployment |

---

## 🗂️ Project Structure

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
```

---

## ⚡ Quick Setup (Local)

### Step 1 – Prerequisites

Make sure you have:
- **Python 3.10 or 3.11** — [Download](https://www.python.org/downloads/)
- **Tesseract OCR** — Required for scanned image OCR

**Install Tesseract:**

| OS | Command |
|---|---|
| Windows | Download installer: https://github.com/UB-Mannheim/tesseract/wiki |
| macOS | `brew install tesseract` |
| Ubuntu/Debian | `sudo apt-get install tesseract-ocr` |

> **Windows Note:** After installing Tesseract, add it to your PATH or set in code:  
> `pytesseract.pytesseract.tesseract_cmd = r'C:\Program Files\Tesseract-OCR\tesseract.exe'`

---

### Step 2 – Clone / Download the Project

```bash
# If using git:
git clone https://github.com/YOUR_USERNAME/doc-qa-system.git
cd doc-qa-system

# Or navigate to the folder:
cd C:\Users\Dhichu\OneDrive\Desktop\doc-qa-system
```

---

### Step 3 – Create a Virtual Environment

```bash
# Windows (Command Prompt)
python -m venv venv
venv\Scripts\activate

# macOS / Linux
python3 -m venv venv
source venv/bin/activate
```

You should see `(venv)` at the start of your terminal prompt.

---

### Step 4 – Install Dependencies

```bash
pip install -r requirements.txt
```

> ⏳ First install takes 5–15 minutes (downloads PyTorch + Transformers).  
> Models (~1.5 GB) are auto-downloaded on **first run**.

---

### Step 5 – Start the Backend (FastAPI)

Open **Terminal 1** and run:

```bash
python app/main.py
```

Expected output:
```
INFO:     Uvicorn running on http://0.0.0.0:8000 (Press CTRL+C to quit)
```

Visit http://localhost:8000/docs to see the Swagger API documentation.

---

### Step 6 – Start the Frontend (Streamlit)

Open **Terminal 2** and run:

```bash
streamlit run frontend/streamlit_app.py
```

Expected output:
```
  You can now view your Streamlit app in your browser.
  Local URL: http://localhost:8501
```

The browser should open automatically at **http://localhost:8501**

---

## 🎮 How to Use

### Upload a Document
1. In the **left sidebar**, click **"Browse files"**
2. Select a PDF, image, or .txt file
3. Click **"🚀 Process Document"**
4. Wait for the green success message

### Ask Questions
1. Go to the **"💬 Ask Questions"** tab
2. Type a question in the text box (e.g., `"What is the invoice total?"`)
3. Click **"🔍 Get Answer"**
4. View the answer + the source chunks used

### Summarize
1. Go to the **"📋 Summarize"** tab
2. Click **"📋 Generate Summary"**

### Extract Entities
1. Go to the **"🏷️ Entities"** tab
2. Click **"🏷️ Extract Entities"**
3. View organizations, persons, dates, and amounts

---

## 🧪 Test with Sample Documents

The `sample_docs/` folder has two ready-to-use test files:

**sample_invoice.txt** — Try asking:
- `"What is the invoice total?"`
- `"Who is the vendor?"`
- `"What are the payment terms?"`
- `"What is the due date?"`

**sample_contract.txt** — Try asking:
- `"What is the total contract value?"`
- `"Who are the parties involved?"`
- `"What is the termination notice period?"`
- `"What are the payment milestones?"`

---

## 🐳 Docker Deployment

```bash
# Build the image
docker build -t doc-qa-system .

# Run (both API + Streamlit start automatically)
docker run -p 8000:8000 -p 8501:8501 doc-qa-system
```

Then visit:
- Frontend: http://localhost:8501
- API Docs: http://localhost:8000/docs

---

## 🌐 Deploy to Render (Free Tier)

1. Push your code to GitHub
2. Go to https://render.com → New Web Service
3. Connect your repo
4. Build command: `pip install -r requirements.txt`
5. Start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
6. Add env var: `PORT=8000`

For the Streamlit frontend, create a **separate** Render service:
- Start command: `streamlit run frontend/streamlit_app.py --server.port $PORT --server.address 0.0.0.0`
- Update `API_BASE` in `streamlit_app.py` to point to your Render backend URL

---

## 🤗 Deploy to Hugging Face Spaces

1. Create a new Space at https://huggingface.co/spaces
2. Select **Streamlit** as the SDK
3. Upload all files
4. The `app.py` should be your `frontend/streamlit_app.py` (rename it)
5. Add a `packages.txt` file with: `tesseract-ocr`

---

## 📡 REST API Reference

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/health` | GET | Health check |
| `/api/v1/upload_document` | POST | Upload + process document |
| `/api/v1/ask_question` | POST | Ask a question (JSON body) |
| `/api/v1/summarize` | POST | Summarize document (form data: doc_id) |
| `/api/v1/entities/{doc_id}` | GET | Extract entities |
| `/api/v1/documents` | GET | List indexed documents |
| `/api/v1/documents/{doc_id}` | DELETE | Remove document |

Full interactive docs: **http://localhost:8000/docs**

---

## 🔧 Configuration

Key settings you can adjust:

| File | Variable | Default | Description |
|---|---|---|---|
| `embeddings.py` | `CHUNK_SIZE` | `500` | Characters per chunk |
| `embeddings.py` | `CHUNK_OVERLAP` | `50` | Overlap between chunks |
| `embeddings.py` | `EMBED_MODEL_NAME` | `all-MiniLM-L6-v2` | Embedding model |
| `qa_engine.py` | `QA_MODEL_NAME` | `flan-t5-base` | QA model |
| `qa_engine.py` | `MAX_CONTEXT_CHARS` | `1500` | Max context passed to LLM |
| `utils.py` | `MAX_FILE_SIZE_MB` | `50` | Max upload size |

---

## 💻 System Requirements

| Component | Minimum | Recommended |
|---|---|---|
| RAM | 4 GB | 8 GB |
| Disk | 5 GB (for models) | 10 GB |
| CPU | Any modern x64 | 4+ cores |
| GPU | Not required | CUDA GPU for speed |
| Python | 3.10 | 3.11 |

---

## 🛠️ Troubleshooting

**"Tesseract not found"**  
→ Install Tesseract and ensure it's in your PATH. On Windows, set the full path in `ocr_engine.py`.

**"CUDA out of memory"**  
→ The default config uses CPU. No GPU needed.

**"Model download stuck"**  
→ First run downloads ~1.5 GB of models. Ensure you have internet and disk space.

**Port already in use**  
→ Change the port in `app/main.py` (uvicorn line) or kill the existing process.

**"No text extracted from PDF"**  
→ The PDF may be a scanned image. The system auto-falls back to OCR, but quality depends on scan resolution (200+ DPI recommended).

---

## 📜 License

MIT License – free to use, modify, and distribute.
