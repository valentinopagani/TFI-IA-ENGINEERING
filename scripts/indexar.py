"""Construye y persiste el índice híbrido FAISS + BM25 sobre data/documentos/.

El corpus usa marcas `[[Pagina N]]` para delimitar páginas reales; cada página se
chunkea por separado (tamaño 150 palabras, solapamiento 30) y cada chunk conserva
su documento y número de página para las citas.
"""

import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src"))

CORPUS_DIR = str(RAIZ / "data" / "documentos")
INDEX_DIR = str(RAIZ / "data" / "index")
CHUNK_SIZE = 150
CHUNK_OVERLAP = 30

PATRON_PAGINA = re.compile(r"^\s*\[\[P[aá]gina\s+(\d+)\]\]\s*$", re.MULTILINE | re.IGNORECASE)


def leer_documento(ruta: str) -> str:
    with open(ruta, "r", encoding="utf-8") as f:
        return f.read()


def paginar(texto: str) -> list[tuple[int, str]]:
    """Devuelve [(numero_pagina, contenido)] según las marcas `[[Pagina N]]`.

    Si un documento no tiene marcas, se considera una única página 1.
    """
    marcas = list(PATRON_PAGINA.finditer(texto))
    if not marcas:
        limpio = texto.strip()
        return [(1, limpio)] if limpio else []

    paginas: list[tuple[int, str]] = []
    for i, marca in enumerate(marcas):
        inicio = marca.end()
        fin = marcas[i + 1].start() if i + 1 < len(marcas) else len(texto)
        contenido = texto[inicio:fin].strip()
        if contenido:
            paginas.append((int(marca.group(1)), contenido))
    return paginas


def chunkear_pagina(
    texto: str,
    documento: str,
    pagina: int,
    tam: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[dict]:
    """Divide una página en chunks de hasta `tam` palabras con `overlap` de solapamiento."""
    palabras = texto.split()
    if not palabras:
        return []
    chunks: list[dict] = []
    paso = max(1, tam - overlap)
    i = 0
    while i < len(palabras):
        bloque = palabras[i : i + tam]
        chunks.append(
            {"contenido": " ".join(bloque), "documento": documento, "pagina": pagina}
        )
        if i + tam >= len(palabras):
            break
        i += paso
    return chunks


def construir_chunks(corpus_dir: str = CORPUS_DIR) -> list[dict]:
    """Recorre el corpus en orden, pagina cada documento y devuelve todos los chunks."""
    todos: list[dict] = []
    raiz = Path(corpus_dir)
    for ruta in sorted(raiz.rglob("*.txt")):
        if not ruta.is_file():
            continue
        nombre = ruta.relative_to(raiz).as_posix()
        texto = leer_documento(str(ruta))
        for numero, contenido in paginar(texto):
            todos.extend(chunkear_pagina(contenido, documento=nombre, pagina=numero))
    return todos


def indexar_corpus(
    corpus_dir: str = CORPUS_DIR,
    index_dir: str = INDEX_DIR,
    llm=None,
    tracer=None,
) -> dict:
    """Construye el índice a partir del corpus y lo guarda en `index_dir`."""
    from asesor_alquileres.adapters.outbound.faiss_bm25_retriever import FaissBm25Retriever

    if llm is None:
        from asesor_alquileres.config import config

        llm = config.llm
        tracer = tracer or config.tracer

    chunks = construir_chunks(corpus_dir)
    if not chunks:
        raise RuntimeError(f"No se encontraron documentos para indexar en {corpus_dir}")

    retriever = FaissBm25Retriever(llm=llm, index_dir=index_dir, tracer=tracer)
    retriever.indexar(chunks)
    retriever.guardar(index_dir)

    paginas = {(c["documento"], c["pagina"]) for c in chunks}
    return {
        "documentos": len({c["documento"] for c in chunks}),
        "paginas": len(paginas),
        "chunks": len(chunks),
        "dim": retriever.meta.get("dim"),
        "modelo_embedding": retriever.meta.get("modelo_embedding"),
        "index_dir": index_dir,
    }


def main() -> None:
    from asesor_alquileres.config import config

    resumen = indexar_corpus(
        index_dir=config.ruta_indice, llm=config.llm, tracer=config.tracer
    )
    print("Índice RAG construido:")
    print(json.dumps(resumen, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
