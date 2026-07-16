# Cloud-agnostic image: runs unchanged on AWS/GCP/Azure/on-prem/air-gapped.
FROM python:3.12-slim AS base

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    AGENTIC_DATA_DIR=/data

WORKDIR /app

COPY pyproject.toml README.md ./
COPY src ./src
COPY configs ./configs

# Anthropic + OpenAI-compatible providers by default; add extras as needed
RUN pip install ".[anthropic,openai]"

RUN useradd --create-home appuser && mkdir -p /data && chown appuser /data
USER appuser

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c \
    "import httpx; httpx.get('http://localhost:8000/v1/health').raise_for_status()"

CMD ["uvicorn", "agentic.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
