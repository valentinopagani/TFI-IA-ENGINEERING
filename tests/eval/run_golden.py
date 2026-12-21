"""Ejecuta el golden set y mide recuperación, citas y respuesta por separado.

Modos:
- `completo` (por defecto): usa el LLM para responder RAG y cláusulas.
- `recuperacion`: no llama al LLM; mide Hit@5, MRR y citas con el índice real y
  evalúa solo lo determinista (costos). Las métricas de respuesta RAG/cláusula
  quedan en `null` / `respuesta_evaluada=False` (no se inventan valores).

Métricas:
- Recuperación (rag y clausula): Hit@5 y MRR a nivel documento.
- Citas: precisión/recall/F1 sobre pares exactos (documento, página).
- Respuesta: F1 de tokens de contenido para rag/clausula; total exacto para costo;
  polaridad (aplica/no aplica) para clausula.

Salida: tests/eval/golden_results.jsonl (una línea por ítem + resumen final).
Requiere el índice RAG construido (scripts/indexar.py); el modo `completo` además
requiere una OPENAI_API_KEY válida con cuota disponible.
"""

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(RAIZ / "src"))

from dotenv import load_dotenv

load_dotenv(RAIZ / ".env")

# El tracer del proyecto es local (data/trazas.jsonl); se evita el ruido de LangSmith.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

from asesor_alquileres.config import config

GOLDEN_PATH = str(RAIZ / "data" / "golden_set.jsonl")
RESULTADOS_PATH = str(RAIZ / "tests" / "eval" / "golden_results.jsonl")

_STOPWORDS = {
    "de", "la", "el", "en", "y", "a", "que", "los", "las", "del", "se", "por", "un",
    "una", "para", "con", "no", "es", "al", "lo", "como", "su", "sus", "le", "mas",
    "o", "si", "the", "of", "and", "to", "in", "is",
}
_UMBRAL_F1_RESPUESTA = 0.5


def cargar_golden(ruta: str) -> list[dict[str, Any]]:
    items = []
    with open(ruta, encoding="utf-8") as f:
        for linea in f:
            linea = linea.strip()
            if linea:
                items.append(json.loads(linea))
    return items


def _normalizar(texto: str) -> str:
    texto = "".join(
        c for c in unicodedata.normalize("NFD", str(texto)) if unicodedata.category(c) != "Mn"
    )
    return re.sub(r"\s+", " ", texto.lower()).strip()


def _tokens_contenido(texto: str) -> list[str]:
    return [
        t for t in re.findall(r"\w+", _normalizar(texto))
        if t not in _STOPWORDS and len(t) > 1
    ]


def f1_respuesta(esperada: str, obtenida: str) -> float:
    """F1 de bolsa de palabras (tokens de contenido) entre respuesta esperada y obtenida."""
    a = Counter(_tokens_contenido(esperada))
    b = Counter(_tokens_contenido(obtenida))
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    comunes = sum((a & b).values())
    precision = comunes / sum(b.values())
    recall = comunes / sum(a.values())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def hit_at_k(documentos_obtenidos: list[str], citas_esperadas: list[dict], k: int = 5) -> float:
    obtenidos = set(documentos_obtenidos[:k])
    esperados = {c["documento"] for c in citas_esperadas}
    return 1.0 if obtenidos & esperados else 0.0


def mrr(documentos_obtenidos: list[str], citas_esperadas: list[dict], k: int = 5) -> float:
    esperados = {c["documento"] for c in citas_esperadas}
    for rank, doc in enumerate(documentos_obtenidos[:k], start=1):
        if doc in esperados:
            return 1.0 / rank
    return 0.0


def citas_exactas(citas_obtenidas: list[dict], citas_esperadas: list[dict]) -> dict[str, float]:
    """Precisión/recall/F1 sobre pares (documento, página)."""
    if not citas_esperadas:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    obtenidas = {(c["documento"], c["pagina"]) for c in citas_obtenidas}
    esperadas = {(c["documento"], c["pagina"]) for c in citas_esperadas}
    comunes = len(obtenidas & esperadas)
    precision = comunes / len(obtenidas) if obtenidas else 0.0
    recall = comunes / len(esperadas) if esperadas else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def evaluar_item(item: dict[str, Any], modo: str = "completo") -> dict[str, Any]:
    tipo = item.get("tipo", "rag")
    pregunta = item["pregunta"]
    esperada = item.get("respuesta_esperada", "")
    citas_esperadas = item.get("citas_esperadas", [])

    retrieval: dict[str, float] | None = None
    citas_metricas: dict[str, float] | None = None
    aplica = None
    evaluada = True

    if tipo == "costo":
        inmueble_id = item.get("inmueble_id") or pregunta.split()[-1]
        resultado = config.use_cases["calcular_costo"].ejecutar(inmueble_id)
        respuesta_texto = resultado.detalle
        total_esperado = float(item.get("total_esperado", 0.0))
        correcta = abs(float(resultado.total) - total_esperado) < 0.01
        f1 = 1.0 if correcta else 0.0
        extra = {"total_obtenido": resultado.total, "total_esperado": total_esperado}
    elif modo == "recuperacion":
        if tipo == "clausula":
            contrato_id = item.get("contrato_id", "contrato_001")
            if config.repository.obtener_contrato(contrato_id) is None:
                raise ValueError(f"Contrato inexistente en el golden set: {contrato_id}")
        resultados = config.retriever.buscar(pregunta, k=5)
        docs_obtenidos = [r.documento for r in resultados]
        citas_obtenidas = [
            {"documento": r.documento, "pagina": r.pagina} for r in resultados
        ]
        retrieval = {
            "hit_at_5": hit_at_k(docs_obtenidos, citas_esperadas),
            "mrr": mrr(docs_obtenidos, citas_esperadas),
        }
        citas_metricas = citas_exactas(citas_obtenidas, citas_esperadas)
        # Sin LLM no hay respuesta generada: no se evalúa ni se inventa.
        evaluada = False
        f1 = None
        correcta = None
        respuesta_texto = None
        extra = {}
    elif tipo == "clausula":
        contrato_id = item.get("contrato_id", "contrato_001")
        resultado = config.use_cases["verificar_clausula"].ejecutar(contrato_id, pregunta)
        respuesta_texto = resultado.get("explicacion", "")
        aplica = resultado.get("aplica")
        citas_obtenidas = resultado.get("citas", [])
        docs_obtenidos = [c["documento"] for c in citas_obtenidas]
        retrieval = {
            "hit_at_5": hit_at_k(docs_obtenidos, citas_esperadas),
            "mrr": mrr(docs_obtenidos, citas_esperadas),
        }
        citas_metricas = citas_exactas(citas_obtenidas, citas_esperadas)
        esperada_norm = _normalizar(esperada)
        polaridad_esperada = not ("nula" in esperada_norm or "no aplica" in esperada_norm)
        f1 = f1_respuesta(esperada, respuesta_texto)
        correcta = (aplica is polaridad_esperada) and f1 >= _UMBRAL_F1_RESPUESTA
        extra = {"aplica": aplica, "polaridad_esperada": polaridad_esperada}
    else:
        resultado = config.use_cases["responder_consulta"].ejecutar(pregunta, k=5)
        respuesta_texto = resultado.get("respuesta", "")
        citas_obtenidas = resultado.get("citas", [])
        docs_obtenidos = resultado.get("documentos", [])
        retrieval = {
            "hit_at_5": hit_at_k(docs_obtenidos, citas_esperadas),
            "mrr": mrr(docs_obtenidos, citas_esperadas),
        }
        citas_metricas = citas_exactas(citas_obtenidas, citas_esperadas)
        f1 = f1_respuesta(esperada, respuesta_texto)
        correcta = f1 >= _UMBRAL_F1_RESPUESTA
        extra = {}

    return {
        "modo": modo,
        "pregunta": pregunta,
        "tipo": tipo,
        **extra,
        "recuperacion": retrieval,
        "citas": citas_metricas,
        "respuesta_evaluada": evaluada,
        "respuesta_f1": round(f1, 4) if f1 is not None else None,
        "respuesta_correcta": bool(correcta) if evaluada and correcta is not None else None,
        "respuesta_obtenida": respuesta_texto,
    }


def _promedio(valores: list[float]) -> float:
    return round(sum(valores) / len(valores), 4) if valores else 0.0


def _promedio_o_none(valores: list[float]) -> float | None:
    return _promedio(valores) if valores else None


def agregar_por_tipo(resultados: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    resumen: dict[str, dict[str, Any]] = {}
    for tipo in sorted({r["tipo"] for r in resultados}):
        items = [r for r in resultados if r["tipo"] == tipo]
        con_retrieval = [r for r in items if r["recuperacion"]]
        evaluados = [r for r in items if r["respuesta_evaluada"]]
        resumen[tipo] = {
            "n": len(items),
            "hit_at_5_promedio": _promedio_o_none(
                [r["recuperacion"]["hit_at_5"] for r in con_retrieval]
            ),
            "mrr_promedio": _promedio_o_none([r["recuperacion"]["mrr"] for r in con_retrieval]),
            "citas_f1_promedio": _promedio_o_none([r["citas"]["f1"] for r in con_retrieval]),
            "respuesta_evaluada": len(evaluados),
            "respuesta_no_evaluada": len(items) - len(evaluados),
            "respuesta_f1_promedio": _promedio_o_none(
                [float(r["respuesta_f1"]) for r in evaluados if r["respuesta_f1"] is not None]
            ),
            "respuesta_correcta_rate": _promedio_o_none(
                [1.0 if r["respuesta_correcta"] else 0.0 for r in evaluados]
            ),
        }
    return resumen


def main() -> None:
    parser = argparse.ArgumentParser(description="Evalúa el golden set")
    parser.add_argument(
        "--modo",
        choices=["completo", "recuperacion"],
        default="completo",
        help=(
            "completo: RAG/cláusula con LLM + recuperación; recuperacion: sin LLM, "
            "solo recuperación/citas/costos (métricas de respuesta RAG/cláusula = null)"
        ),
    )
    parser.add_argument("--salida", default=RESULTADOS_PATH)
    args = parser.parse_args()

    if not config.cargar_rag():
        print(
            "ERROR: no hay índice RAG en",
            config.ruta_indice,
            "- ejecutá primero: python scripts/indexar.py",
        )
        sys.exit(1)

    items = cargar_golden(GOLDEN_PATH)
    resultados = [evaluar_item(item, modo=args.modo) for item in items]

    con_retrieval = [r for r in resultados if r["recuperacion"]]
    evaluados = [r for r in resultados if r["respuesta_evaluada"]]
    resumen = {
        "modo": args.modo,
        "total": len(resultados),
        "items_con_recuperacion": len(con_retrieval),
        "hit_at_5_promedio": _promedio([r["recuperacion"]["hit_at_5"] for r in con_retrieval]),
        "mrr_promedio": _promedio([r["recuperacion"]["mrr"] for r in con_retrieval]),
        "citas_f1_promedio": _promedio([r["citas"]["f1"] for r in con_retrieval]),
        "items_con_respuesta_evaluada": len(evaluados),
        "items_respuesta_no_evaluada": len(resultados) - len(evaluados),
        "respuesta_f1_promedio": _promedio_o_none(
            [float(r["respuesta_f1"]) for r in evaluados if r["respuesta_f1"] is not None]
        ),
        "respuesta_correcta_rate": _promedio_o_none(
            [1.0 if r["respuesta_correcta"] else 0.0 for r in evaluados]
        ),
        "por_tipo": agregar_por_tipo(resultados),
    }

    with open(args.salida, "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in resultados)
        f.write(json.dumps({"resumen": resumen}, ensure_ascii=False) + "\n")

    print(f"=== RESULTADOS GOLDEN SET (modo={args.modo}) ===")
    for k, v in resumen.items():
        if k == "por_tipo":
            continue
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        elif v is None:
            print(f"{k}: null (no evaluado)")
        else:
            print(f"{k}: {v}")
    print("\n--- Por tipo ---")
    for tipo, m in resumen["por_tipo"].items():
        print(f"{tipo}: {json.dumps(m, ensure_ascii=False)}")
    print(f"\nDetalle guardado en {args.salida}")


if __name__ == "__main__":
    main()
