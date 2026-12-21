"""Compara recuperación densa (FAISS) vs léxica (BM25) vs híbrida (RRF) en el golden set.

No usa LLM: solo embeddings locales (fastembed) y el índice real ya construido con
`scripts/indexar.py`. Mide Hit@5, MRR y precisión/recall/F1 de citas (documento, página).

Uso:
    python scripts/comparar_retrievers.py
    python scripts/comparar_retrievers.py --salida docs/resultados/comparacion_retrievers.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

# El tracer es local; se evita ruido de LangSmith si el .env tiene tracing activo.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

from asesor_alquileres.config import config

GOLDEN_PATH = RAIZ / "data" / "golden_set.jsonl"
SALIDA_POR_DEFECTO = RAIZ / "docs" / "resultados" / "comparacion_retrievers.json"
K = 5


def _cargar_items() -> list[dict[str, Any]]:
    items = []
    with open(GOLDEN_PATH, encoding="utf-8") as archivo:
        for linea in archivo:
            linea = linea.strip()
            if linea:
                items.append(json.loads(linea))
    # Solo ítems con citas esperadas (los de costo no tienen recuperación)
    return [i for i in items if i.get("citas_esperadas")]


def _metricas(resultados, citas_esperadas: list[dict[str, Any]]) -> dict[str, float]:
    docs = [r.documento for r in resultados]
    pares = [(r.documento, r.pagina) for r in resultados]
    esperados_docs = {c["documento"] for c in citas_esperadas}
    esperados_pares = {(c["documento"], c["pagina"]) for c in citas_esperadas}

    hit = 1.0 if set(docs) & esperados_docs else 0.0
    mrr = next((1.0 / r for r, d in enumerate(docs, start=1) if d in esperados_docs), 0.0)

    comunes = len(set(pares) & esperados_pares)
    precision = comunes / len(set(pares)) if pares else 0.0
    recall = comunes / len(esperados_pares) if esperados_pares else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "hit_at_5": hit,
        "mrr": mrr,
        "citas_precision": precision,
        "citas_recall": recall,
        "citas_f1": f1,
    }


def _promedio(valores: list[float]) -> float:
    return round(sum(valores) / len(valores), 4) if valores else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="Compara retriever denso vs BM25 vs híbrido")
    parser.add_argument("--salida", default=str(SALIDA_POR_DEFECTO))
    args = parser.parse_args()

    if not config.cargar_rag():
        print(
            "ERROR: no hay índice RAG en",
            config.ruta_indice,
            "— ejecutá primero: python scripts/indexar.py",
        )
        sys.exit(1)

    items = _cargar_items()
    metodos = {
        "densa": config.retriever.buscar_denso,
        "bm25": config.retriever.buscar_bm25,
        "hibrida_rrf": config.retriever.buscar,
    }

    # Warm-up: carga el modelo de embeddings local fuera de la medición de latencia
    config.llm.embedding("consulta de calentamiento")

    detalle: list[dict[str, Any]] = []
    resumen: dict[str, Any] = {"k": K, "n_preguntas": len(items), "metodos": {}}

    for nombre, funcion in metodos.items():
        filas = []
        latencias = []
        for item in items:
            t0 = time.perf_counter()
            resultados = funcion(item["pregunta"], k=K)
            latencias.append((time.perf_counter() - t0) * 1000)
            fila = {
                "pregunta": item["pregunta"],
                "tipo": item.get("tipo", "rag"),
                **_metricas(resultados, item["citas_esperadas"]),
                "documentos_top5": [r.documento for r in resultados],
                "citas_top5": [
                    {"documento": r.documento, "pagina": r.pagina} for r in resultados
                ],
            }
            filas.append(fila)
            detalle.append({"metodo": nombre, **fila})

        por_tipo = {}
        for tipo in sorted({f["tipo"] for f in filas}):
            del_tipo = [f for f in filas if f["tipo"] == tipo]
            por_tipo[tipo] = {
                "n": len(del_tipo),
                "hit_at_5": _promedio([f["hit_at_5"] for f in del_tipo]),
                "mrr": _promedio([f["mrr"] for f in del_tipo]),
                "citas_f1": _promedio([f["citas_f1"] for f in del_tipo]),
            }

        resumen["metodos"][nombre] = {
            "hit_at_5": _promedio([f["hit_at_5"] for f in filas]),
            "mrr": _promedio([f["mrr"] for f in filas]),
            "citas_precision": _promedio([f["citas_precision"] for f in filas]),
            "citas_recall": _promedio([f["citas_recall"] for f in filas]),
            "citas_f1": _promedio([f["citas_f1"] for f in filas]),
            "latencia_promedio_ms": round(sum(latencias) / len(latencias), 2),
            "por_tipo": por_tipo,
        }

    salida = Path(args.salida)
    salida.parent.mkdir(parents=True, exist_ok=True)
    salida.write_text(
        json.dumps({"resumen": resumen, "detalle": detalle}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print(f"=== COMPARACIÓN DE RETRIEVERS (k={K}, n={len(items)}) ===")
    print(f"{'método':<14} {'Hit@5':>7} {'MRR':>7} {'P@citas':>8} {'R@citas':>8} {'F1@citas':>9} {'lat_ms':>8}")
    for nombre, m in resumen["metodos"].items():
        print(
            f"{nombre:<14} {m['hit_at_5']:>7.4f} {m['mrr']:>7.4f} "
            f"{m['citas_precision']:>8.4f} {m['citas_recall']:>8.4f} "
            f"{m['citas_f1']:>9.4f} {m['latencia_promedio_ms']:>8.2f}"
        )
    print(f"\nDetalle guardado en {salida}")


if __name__ == "__main__":
    main()
