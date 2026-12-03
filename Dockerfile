# Single-container build for Hugging Face Spaces (sdk: docker).
#
# One image serves both halves: the API and the built SPA on the same origin,
# which is what lets the frontend's relative /api/v1 calls work with no proxy
# and no CORS. Spaces exposes one port, so this is not a convenience - it is
# the only shape that fits.
#
# Three deliberate choices:
#
#  - torch comes from PyTorch's CPU index. The default wheel bundles CUDA and
#    pushes the image past 6 GB for GPU libraries a CPU Space can never use.
#  - the embedding model is downloaded during the build, so the first visitor
#    does not wait on it and the container cannot silently come up on the
#    hashing fallback because a runtime download failed.
#  - the demo workspace is seeded during the build, not at boot. That makes
#    startup instant, keeps a second process off the SQLite file, and means a
#    free Space that restarts onto a clean disk always comes back with the
#    demo intact.
#
# Local equivalent:
#   docker build -t docintel . && docker run -p 7860:7860 docintel

# ---------------------------------------------------------------- frontend --
FROM node:20-slim AS frontend

WORKDIR /build
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# ----------------------------------------------------------------- runtime --
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/home/appuser/.cache/huggingface \
    FRONTEND_DIR=/app/static \
    ENVIRONMENT=production \
    STORAGE_DIR=/data/documents \
    DATABASE_URL=sqlite:////data/app.db \
    PORT=7860

# tesseract-ocr: scanned PDFs. libgl1/libglib2.0-0: PyMuPDF rendering.
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr \
        libgl1 \
        libglib2.0-0 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Spaces runs the container as uid 1000.
RUN useradd --create-home --uid 1000 appuser

WORKDIR /app

COPY backend/requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir torch==2.5.1 \
        --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir \
        sentence-transformers==3.3.1 \
        pytesseract==0.3.13 \
        Pillow==11.1.0

COPY backend/ /app/
COPY evaluation/ /evaluation/
COPY --from=frontend /build/dist /app/static

# scripts/ resolves the corpus at <repo root>/evaluation/...; from
# /app/scripts/ that root is /, which is why evaluation lands at /evaluation.

# Model, corpus and demo workspace are all built into the image. SECRET_KEY is
# a build-time throwaway: seeding only writes rows, and the runtime key comes
# from the Space's own secret.
RUN SECRET_KEY=build-time-only-not-used-at-runtime-0123456789 \
    python -c "from sentence_transformers import SentenceTransformer; \
SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')" \
    && mkdir -p /data/documents \
    && SECRET_KEY=build-time-only-not-used-at-runtime-0123456789 \
       python -m scripts.make_sample_docs \
    && SECRET_KEY=build-time-only-not-used-at-runtime-0123456789 \
       python -m scripts.seed_demo \
    && chown -R appuser:appuser /app /data /home/appuser /evaluation

USER appuser

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl -fsS http://localhost:7860/api/v1/health || exit 1

COPY --chown=appuser:appuser infrastructure/docker/start.sh /app/start.sh
CMD ["bash", "/app/start.sh"]
