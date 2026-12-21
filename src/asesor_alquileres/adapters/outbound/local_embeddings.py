"""Embeddings densos locales (ONNX vía fastembed) para el retriever híbrido.

Se usan cuando el proveedor de chat no ofrece API de embeddings (p. ej. OpenRouter).
El modelo multilingüe se descarga una vez y queda cacheado por fastembed.
"""

import os
import time
from pathlib import Path

from asesor_alquileres.application.ports.tracer_port import TracerPort

MODELO_LOCAL_POR_DEFECTO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
# Caché local al proyecto (ignorada por git) en vez del /tmp del sistema
CACHE_LOCAL_POR_DEFECTO = str(
    Path(__file__).resolve().parents[4] / "data" / "fastembed_cache"
)


class LocalEmbeddings:
    def __init__(self, modelo: str | None = None, tracer: TracerPort | None = None):
        self.modelo = modelo or os.getenv("EMBEDDING_MODEL") or MODELO_LOCAL_POR_DEFECTO
        self.cache_dir = os.getenv("FASTEMBED_CACHE_DIR") or CACHE_LOCAL_POR_DEFECTO
        self.tracer = tracer
        self._model = None
        self._dim: int | None = None

    def _cargar(self):
        if self._model is None:
            from fastembed import TextEmbedding

            try:
                # Si el modelo ya está en caché, evita la verificación remota (latencia alta)
                self._model = TextEmbedding(
                    model_name=self.modelo,
                    cache_dir=self.cache_dir,
                    local_files_only=True,
                )
            except Exception:  # noqa: BLE001 - caché ausente: se descarga el modelo
                self._model = TextEmbedding(model_name=self.modelo, cache_dir=self.cache_dir)
        return self._model

    def embedding(self, texto: str) -> list[float]:
        t0 = time.perf_counter()
        vector = next(iter(self._cargar().embed([texto])))
        salida = [float(x) for x in vector]
        self._dim = len(salida)
        if self.tracer:
            self.tracer.registrar_paso(
                "embedding.local",
                (time.perf_counter() - t0) * 1000,
                metadata={"modelo": self.modelo},
            )
        return salida

    @property
    def dim(self) -> int:
        if self._dim is None:
            self.embedding("dimensión")
        return int(self._dim or 0)
