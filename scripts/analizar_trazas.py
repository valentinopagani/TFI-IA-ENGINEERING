"""Analiza las trazas locales (data/trazas.jsonl): latencias, tokens, costos y pasos lentos.

Uso:
    python scripts/analizar_trazas.py
    python scripts/analizar_trazas.py --ruta data/trazas.jsonl --json
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

RAIZ = Path(__file__).resolve().parents[1]
RUTA_POR_DEFECTO = str(RAIZ / "data" / "trazas.jsonl")


def cargar_eventos(ruta: str) -> list[dict[str, Any]]:
    eventos: list[dict[str, Any]] = []
    if not Path(ruta).exists():
        return eventos
    with open(ruta, encoding="utf-8") as archivo:
        for cruda in archivo:
            linea = cruda.strip()
            if not linea:
                continue
            try:
                eventos.append(json.loads(linea))
            except json.JSONDecodeError:
                continue
    return eventos


def percentil(valores: list[float], p: float) -> float:
    if not valores:
        return 0.0
    ordenados = sorted(valores)
    posicion = round((p / 100) * (len(ordenados) - 1))
    indice = max(0, min(len(ordenados) - 1, posicion))
    return float(ordenados[indice])


def analizar(eventos: list[dict[str, Any]]) -> dict[str, Any]:
    pasos = [e for e in eventos if e.get("tipo") == "paso"]
    trazas = [e for e in eventos if e.get("tipo") == "traza"]

    por_nombre: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for paso in pasos:
        por_nombre[paso.get("nombre", "desconocido")].append(paso)

    por_paso = []
    for nombre, items in sorted(por_nombre.items()):
        latencias = [float(i.get("latencia_ms", 0.0)) for i in items]
        por_paso.append(
            {
                "nombre": nombre,
                "llamadas": len(items),
                "latencia_promedio_ms": round(sum(latencias) / len(latencias), 2),
                "p95_ms": round(percentil(latencias, 95), 2),
                "max_ms": round(max(latencias), 2),
                "tokens_entrada": sum(int(i.get("tokens_entrada", 0)) for i in items),
                "tokens_salida": sum(int(i.get("tokens_salida", 0)) for i in items),
                "costo_usd": round(sum(float(i.get("costo_usd", 0.0)) for i in items), 6),
            }
        )

    por_dia: dict[str, dict[str, float]] = defaultdict(
        lambda: {"pasos": 0, "tokens": 0, "costo_usd": 0.0}
    )
    for paso in pasos:
        dia = str(paso.get("timestamp", ""))[:10] or "desconocido"
        por_dia[dia]["pasos"] += 1
        por_dia[dia]["tokens"] += int(paso.get("tokens_entrada", 0)) + int(
            paso.get("tokens_salida", 0)
        )
        por_dia[dia]["costo_usd"] = round(
            por_dia[dia]["costo_usd"] + float(paso.get("costo_usd", 0.0)), 6
        )

    paso_mas_lento = max(
        pasos, key=lambda p: float(p.get("latencia_ms", 0.0)), default=None
    )

    return {
        "totales": {
            "eventos": len(eventos),
            "pasos": len(pasos),
            "trazas": len(trazas),
            "tokens_entrada": sum(int(p.get("tokens_entrada", 0)) for p in pasos),
            "tokens_salida": sum(int(p.get("tokens_salida", 0)) for p in pasos),
            "costo_total_usd": round(sum(float(p.get("costo_usd", 0.0)) for p in pasos), 6),
        },
        "por_paso": por_paso,
        "por_dia": dict(sorted(por_dia.items())),
        "paso_mas_lento": (
            {
                "nombre": paso_mas_lento.get("nombre"),
                "latencia_ms": paso_mas_lento.get("latencia_ms"),
            }
            if paso_mas_lento
            else None
        ),
    }


def imprimir(resumen: dict[str, Any]) -> None:
    t = resumen["totales"]
    print("=== RESUMEN DE TRAZAS ===")
    print(
        f"eventos={t['eventos']} pasos={t['pasos']} trazas={t['trazas']} "
        f"tokens_entrada={t['tokens_entrada']} tokens_salida={t['tokens_salida']} "
        f"costo_total_usd={t['costo_total_usd']}"
    )
    print("\n=== POR PASO ===")
    print(
        f"{'paso':<44} {'n':>4} {'prom_ms':>9} {'p95_ms':>9} "
        f"{'max_ms':>9} {'tok_in':>7} {'tok_out':>7} {'usd':>10}"
    )
    for p in resumen["por_paso"]:
        print(
            f"{p['nombre']:<44} {p['llamadas']:>4} "
            f"{p['latencia_promedio_ms']:>9} {p['p95_ms']:>9} "
            f"{p['max_ms']:>9} {p['tokens_entrada']:>7} "
            f"{p['tokens_salida']:>7} {p['costo_usd']:>10}"
        )
    print("\n=== POR DÍA ===")
    for dia, datos in resumen["por_dia"].items():
        print(
            f"{dia}: pasos={datos['pasos']} tokens={datos['tokens']} "
            f"costo_usd={datos['costo_usd']}"
        )
    if resumen["paso_mas_lento"]:
        lento = resumen["paso_mas_lento"]
        print(f"\nPaso más lento: {lento['nombre']} ({lento['latencia_ms']} ms)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Analiza trazas locales en JSONL")
    parser.add_argument("--ruta", default=RUTA_POR_DEFECTO)
    parser.add_argument("--json", action="store_true", help="Salida JSON")
    args = parser.parse_args()

    resumen = analizar(cargar_eventos(args.ruta))
    if args.json:
        print(json.dumps(resumen, ensure_ascii=False, indent=2))
    else:
        imprimir(resumen)


if __name__ == "__main__":
    main()
