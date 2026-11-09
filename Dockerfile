FROM python:3.11-slim
COPY --from=ghcr.io/astral-sh/uv:0.12.5 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_LINK_MODE=copy HF_HOME=/models PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
RUN python -c "from sentence_transformers import SentenceTransformer, CrossEncoder; SentenceTransformer('BAAI/bge-small-en-v1.5'); CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')"
COPY src/ src/
COPY config.yaml ./
COPY dashboard/ dashboard/
COPY scripts/seed.py scripts/seed.py
COPY data/sample/ data/sample/
RUN uv sync --frozen --no-dev
ENV HF_HUB_OFFLINE=1
CMD ["uvicorn", "rag.api:app", "--host", "0.0.0.0", "--port", "8000"]
