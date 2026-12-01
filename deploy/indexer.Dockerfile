# Python indexer (FastAPI). Build context: the rag-indexer repo root.
FROM python:3.12-slim

# git is needed by GitPython to clone repos.
RUN apt-get update \
    && apt-get install -y --no-install-recommends git \
    && rm -rf /var/lib/apt/lists/*

RUN useradd --create-home app
WORKDIR /app
ENV HF_HOME=/app/hf-cache \
    PYTHONUNBUFFERED=1

# CPU-only torch first, so pip does not pull the much bigger CUDA build.
COPY requirements.txt .
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Download both models at build time, so the container starts without internet.
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; \
SentenceTransformer('all-MiniLM-L6-v2'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L6-v2')" \
    && chown -R app:app /app/hf-cache

COPY main.py .
COPY db/ db/

USER app
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000"]
