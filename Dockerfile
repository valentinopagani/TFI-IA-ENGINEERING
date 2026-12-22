FROM python:3.12-slim

ARG UID=1000
ARG GID=1000

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PROYECTO_DIR=/app \
    DATOS_DIR=/app/data

# onnxruntime (fastembed) y faiss-cpu enlazan contra libgomp en Linux
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 1) Metadatos + código para instalar el paquete (setuptools usa src/ y README.md)
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --no-cache-dir --upgrade pip && pip install --no-cache-dir .

# 2) Scripts, corpus, catálogo estructurado y golden set
# (el índice, la DB y las trazas se generan al inicializar / en runtime)
COPY scripts ./scripts
COPY data/documentos ./data/documentos
COPY data/estructurado ./data/estructurado
COPY data/golden_set.jsonl ./data/golden_set.jsonl

# Usuario no root con el mismo UID/GID que el host (bind mount ./data escribible)
RUN groupadd --gid ${GID} app \
    && useradd --uid ${UID} --gid ${GID} --create-home app \
    && chown -R app:app /app/data

USER app

EXPOSE 8000

CMD ["uvicorn", "asesor_alquileres.adapters.inbound.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
