"""Inicializa datos e índice RAG para docker-compose o arranque local.

- Importa los datos estructurados desde los `.txt` versionados hacia SQLite
  (idempotente; no borra visitas ni solicitudes).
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
    from indexar import construir_chunks

    from asesor_alquileres.adapters.outbound.faiss_bm25_retriever import huella_corpus
    from asesor_alquileres.adapters.outbound.importador_txt import importar_datos
    from asesor_alquileres.config import config
    from asesor_alquileres.rutas import ruta_datos_por_defecto

    resumen = importar_datos(config.db_path, ruta_datos_por_defecto())
    print(
        "Datos importados:",
        f"{resumen['inmuebles']} inmuebles, {resumen['contratos']} contratos",
    )

    chunks = construir_chunks()
    huella_actual = huella_corpus(chunks)
    modelo_embed = getattr(config.llm, "modelo_embed", "desconocido")
    if config.cargar_rag():
        meta = config.retriever.meta
        vigente = (
            meta.get("huella_corpus") == huella_actual
            and meta.get("modelo_embedding") == modelo_embed
        )
        if vigente:
            print("Índice RAG: vigente en", config.ruta_indice)
            return
        print("Índice RAG desactualizado (corpus o modelo de embeddings); se reconstruye")

    if not os.getenv("OPENAI_API_KEY"):
        print("AVISO: sin OPENAI_API_KEY; no se construye el índice RAG.")
        return

    try:
        from indexar import indexar_corpus

        resumen_indice = indexar_corpus(
            index_dir=config.ruta_indice, llm=config.llm, tracer=config.tracer
        )
        print("Índice RAG construido:", resumen_indice)
    except Exception as exc:  # noqa: BLE001
        # No se aborta el arranque: la API puede funcionar sin RAG (costo, visitas)
        print("AVISO: no se pudo construir el índice RAG:", type(exc).__name__, str(exc)[:200])


if __name__ == "__main__":
    main()
