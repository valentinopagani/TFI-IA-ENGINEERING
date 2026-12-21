"""Tracer real: persiste pasos y trazas en JSONL y enmascara PII antes de escribir.

Cada línea de `data/trazas.jsonl` es un evento con timestamp, nombre, latencia (ms),
tokens de entrada/salida y costo estimado en USD. `scripts/analizar_trazas.py` agrega
estas métricas para el análisis de trazas del README.
"""

import json
import os
import threading
from datetime import datetime, timezone
from typing import Any

from asesor_alquileres.application.pii import enmascarar_datos
from asesor_alquileres.application.ports.tracer_port import TracerPort


class Tracer(TracerPort):
    def __init__(self, ruta: str = "data/trazas.jsonl", habilitado: bool = True):
        self.ruta = ruta
        self.habilitado = habilitado
        self._lock = threading.Lock()

    def _escribir(self, evento: dict[str, Any]) -> None:
        if not self.habilitado:
            return
        directorio = os.path.dirname(os.path.abspath(self.ruta))
        os.makedirs(directorio, exist_ok=True)
        linea = json.dumps(evento, ensure_ascii=False, default=str)
        with self._lock, open(self.ruta, "a", encoding="utf-8") as archivo:
            archivo.write(linea + "\n")

    def registrar_paso(
        self,
        nombre: str,
        latencia_ms: float,
        tokens_entrada: int = 0,
        tokens_salida: int = 0,
        costo_usd: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._escribir(
            {
                "tipo": "paso",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "nombre": nombre,
                "latencia_ms": round(float(latencia_ms), 2),
                "tokens_entrada": int(tokens_entrada),
                "tokens_salida": int(tokens_salida),
                "costo_usd": round(float(costo_usd), 8),
                "metadata": enmascarar_datos(metadata or {}),
            }
        )

    def trazar(
        self,
        nombre: str,
        pasos: list[dict[str, Any]],
        metadata: dict[str, Any] | None = None,
    ) -> None:
        self._escribir(
            {
                "tipo": "traza",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "nombre": nombre,
                "pasos": enmascarar_datos(pasos),
                "metadata": enmascarar_datos(metadata or {}),
            }
        )
