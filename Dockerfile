FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# 1) Metadatos + código para instalar el paquete (setuptools usa src/ y README.md)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

# 2) Scripts, corpus y datos semilla (el índice y la DB se generan al inicializar)
COPY scripts ./scripts
COPY data/documentos ./data/documentos
COPY data/golden_set.jsonl ./data/golden_set.jsonl

EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=90s --retries=6 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/salud', timeout=3)"

CMD ["uvicorn", "asesor_alquileres.adapters.inbound.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
