"""Tests unitarios de paginación y chunking del corpus (sin embeddings ni red)."""

import importlib.util
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def _cargar_indexar():
    ruta = RAIZ / "scripts" / "indexar.py"
    spec = importlib.util.spec_from_file_location("indexar_script", ruta)
    modulo = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(modulo)
    return modulo


indexar = _cargar_indexar()


def test_paginar_por_marcas():
    texto = "[[Pagina 1]]\nUno\n[[Pagina 5]]\nCinco\n[[Pagina 7]]\nSiete"
    paginas = indexar.paginar(texto)
    assert [p for p, _ in paginas] == [1, 5, 7]
    assert [c for _, c in paginas] == ["Uno", "Cinco", "Siete"]


def test_paginar_sin_marcas_usa_pagina_1():
    assert indexar.paginar("Contenido sin marcas") == [(1, "Contenido sin marcas")]


def test_chunkear_pagina_respeta_tamano_y_overlap():
    palabras = [f"p{i}" for i in range(320)]
    chunks = indexar.chunkear_pagina(" ".join(palabras), "doc.txt", pagina=3, tam=150, overlap=30)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert chunk["documento"] == "doc.txt"
        assert chunk["pagina"] == 3
        assert len(chunk["contenido"].split()) <= 150
    # solapamiento de 30 palabras entre chunks consecutivos (paso = 120)
    primero = chunks[0]["contenido"].split()
    segundo = chunks[1]["contenido"].split()
    assert segundo[:30] == primero[-30:]


def test_corpus_real_tiene_5_documentos_15_paginas_y_16_chunks():
    chunks = indexar.construir_chunks()
    documentos = {c["documento"] for c in chunks}
    paginas = {(c["documento"], c["pagina"]) for c in chunks}
    assert len(documentos) == 5
    assert len(paginas) == 15
    assert len(chunks) == 16
    for chunk in chunks:
        assert chunk["contenido"].strip()
        assert isinstance(chunk["pagina"], int) and chunk["pagina"] >= 1
    # Páginas reales documentadas en el corpus (ley 12-15, etc.)
    assert ("ley_27551.txt", 12) in paginas
    assert ("ley_27551.txt", 15) in paginas
    assert ("guia_inquilino.txt", 3) in paginas
