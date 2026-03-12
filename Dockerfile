# ──────────────────────────────────────────────
# Dockerfile – Intelligent Document QA System
# ──────────────────────────────────────────────

FROM python:3.11-slim

# System dependencies: Tesseract OCR + PDF utilities
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-osd \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender-dev \
    libgomp1 \
    poppler-utils \
    && rm -rf /var/lib/apt/lists/*

# Working directory
WORKDIR /app

# Install Python dependencies first (cached layer)
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/       ./app/
COPY frontend/  ./frontend/

# Create required directories
RUN mkdir -p data/uploads vector_store models

# Expose ports: FastAPI (8000), Streamlit (8501)
EXPOSE 8000 8501

# Default command: start both services via a shell script
COPY docker-entrypoint.sh /docker-entrypoint.sh
RUN chmod +x /docker-entrypoint.sh

CMD ["/docker-entrypoint.sh"]
