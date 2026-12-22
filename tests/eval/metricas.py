"""Métricas compartidas de evaluación: golden set, recuperación y citas exactas."""

import json
from typing import Any


def cargar_golden(ruta: str) -> list[dict[str, Any]]:
    """Lee un golden set JSONL (una pregunta por línea, ignorando líneas vacías)."""
    items: list[dict[str, Any]] = []
    with open(ruta, encoding="utf-8") as archivo:
        for linea in archivo:
            limpia = linea.strip()
            if limpia:
                items.append(json.loads(limpia))
    return items


def promedio(valores: list[float]) -> float:
    """Promedio redondeado a 4 decimales; 0.0 si la lista está vacía."""
    return round(sum(valores) / len(valores), 4) if valores else 0.0


def promedio_o_none(valores: list[float]) -> float | None:
    """Promedio redondeado a 4 decimales; None si la lista está vacía."""
    return promedio(valores) if valores else None


def hit_at_k(
    documentos_obtenidos: list[str],
    citas_esperadas: list[dict[str, Any]],
    k: int = 5,
) -> float:
    """Hit@k a nivel documento: 1.0 si algún documento esperado está en el top-k."""
    obtenidos = set(documentos_obtenidos[:k])
    esperados = {cita["documento"] for cita in citas_esperadas}
    return 1.0 if obtenidos & esperados else 0.0


def mrr(
    documentos_obtenidos: list[str],
    citas_esperadas: list[dict[str, Any]],
    k: int = 5,
) -> float:
    """Reciprocal rank del primer documento esperado dentro del top-k."""
    esperados = {cita["documento"] for cita in citas_esperadas}
    for rank, documento in enumerate(documentos_obtenidos[:k], start=1):
        if documento in esperados:
            return 1.0 / rank
    return 0.0


def citas_exactas(
    citas_obtenidas: list[dict[str, Any]],
    citas_esperadas: list[dict[str, Any]],
) -> dict[str, float]:
    """Precisión/recall/F1 sobre pares exactos (documento, página)."""
    if not citas_esperadas:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    obtenidas = {
        (cita["documento"], cita["pagina"]) for cita in citas_obtenidas
    }
    esperadas = {
        (cita["documento"], cita["pagina"]) for cita in citas_esperadas
    }
    comunes = len(obtenidas & esperadas)
    precision = comunes / len(obtenidas) if obtenidas else 0.0
    recall = comunes / len(esperadas) if esperadas else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {"precision": precision, "recall": recall, "f1": f1}
