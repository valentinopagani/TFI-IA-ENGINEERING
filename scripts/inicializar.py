"""Inicializa datos e índice RAG para docker-compose o arranque local.

- Siembra SQLite si está vacía (idempotente).
- Construye el índice FAISS+BM25 si no existe y hay OPENAI_API_KEY configurada.
  Si no hay clave, avisa y continúa (la API arranca; /consulta responderá que no
  encontró información hasta indexar).
"""

import os
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> None:
    from asesor_alquileres.adapters.outbound.seed_data import sembrar_si_vacia
    from asesor_alquileres.config import config

    datos = sembrar_si_vacia(config.db_path)
    print("Datos semilla:", "cargados" if datos else "ya presentes")

    if config.cargar_rag():
        print("Índice RAG: ya presente en", config.ruta_indice)
        return

    if not os.getenv("OPENAI_API_KEY"):
        print("AVISO: sin OPENAI_API_KEY; no se construye el índice RAG.")
        return

    try:
        from indexar import indexar_corpus

        resumen = indexar_corpus(
            index_dir=config.ruta_indice, llm=config.llm, tracer=config.tracer
        )
        print("Índice RAG construido:", resumen)
    except Exception as exc:  # noqa: BLE001
        # No se aborta el arranque: la API puede funcionar sin RAG (costo, visitas)
        print("AVISO: no se pudo construir el índice RAG:", type(exc).__name__, str(exc)[:200])


if __name__ == "__main__":
    main()
