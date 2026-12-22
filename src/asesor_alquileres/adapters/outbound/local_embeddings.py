"""Embeddings densos locales (ONNX vía fastembed) para el retriever híbrido.

Se usan cuando el proveedor de chat no ofrece API de embeddings (p. ej. OpenRouter).
El modelo multilingüe se descarga una vez y queda cacheado por fastembed.
"""

import os
import time
from typing import Any

from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.tracer_nulo import NullTracer
from asesor_alquileres.rutas import ruta_datos_por_defecto

MODELO_LOCAL_POR_DEFECTO = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


class LocalEmbeddings:
    def __init__(self, modelo: str | None = None, tracer: TracerPort | None = None):
        self.modelo = modelo or MODELO_LOCAL_POR_DEFECTO
        # Caché local al proyecto (ignorada por git) en vez del /tmp del sistema
        self.cache_dir = os.getenv("FASTEMBED_CACHE_DIR") or str(
            ruta_datos_por_defecto() / "fastembed_cache"
        )
        self.tracer = tracer or NullTracer()
        self._model: Any = None

    def _cargar(self) -> Any:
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
        self.tracer.registrar_paso(
            "embedding.local",
            (time.perf_counter() - t0) * 1000,
            metadata={"modelo": self.modelo},
        )
        return salida
