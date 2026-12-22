"""Utilidades de test para leer las trazas JSONL reales."""

import json
from pathlib import Path
from typing import Any


def leer_eventos(ruta: str | Path) -> list[dict[str, Any]]:
    archivo = Path(ruta)
    if not archivo.exists():
        return []
    eventos: list[dict[str, Any]] = []
    for linea in archivo.read_text(encoding="utf-8").splitlines():
        limpia = linea.strip()
        if limpia:
            eventos.append(json.loads(limpia))
    return eventos


def paso_por_nombre(eventos: list[dict[str, Any]], nombre: str) -> dict[str, Any]:
    return [evento for evento in eventos if evento.get("nombre") == nombre][-1]
