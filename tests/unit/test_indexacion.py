"""Tests unitarios de paginación y chunking del corpus (sin embeddings ni red)."""

import importlib.util
from pathlib import Path

RAIZ = Path(__file__).resolve().parents[2]


def _cargar_indexar():
    ruta = RAIZ / "scripts" / "indexar.py"
    spec = importlib.util.spec_from_file_location("indexar_script", ruta)
    modulo = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(modulo)
    return modulo


indexar = _cargar_indexar()


def test_paginar_por_marcas():
    texto = "[[Pagina 1]]\nUno\n[[Pagina 5]]\nCinco\n[[Pagina 7]]\nSiete"
    paginas = indexar.paginar(texto)
    assert [p for p, _ in paginas] == [1, 5, 7]
    assert [c for _, c in paginas] == ["Uno", "Cinco", "Siete"]


def test_paginar_ignora_cabecera_previa_a_la_primera_marca():
    texto = (
        "id: contrato_001\nfecha_inicio: 2025-01-01\n"
        "[[Pagina 1]]\nUno\n[[Pagina 2]]\nDos"
    )
    assert indexar.paginar(texto) == [(1, "Uno"), (2, "Dos")]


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


def test_corpus_real_incluye_ccyc_ley_27737_y_contratos():
    chunks = indexar.construir_chunks()
    documentos = {c["documento"] for c in chunks}
    paginas = {(c["documento"], c["pagina"]) for c in chunks}

    assert documentos == {
        "ccyc_locaciones.txt",
        "ley_27737.txt",
        "guia_inquilino.txt",
        "glosario_clausulas.txt",
        "reglamento_expensas.txt",
        "contrato_modelo.txt",
        "contratos/contrato_001.txt",
        "contratos/contrato_002.txt",
        "contratos/contrato_003.txt",
        "contratos/contrato_004.txt",
        "contratos/contrato_005.txt",
    }
    assert len(paginas) == 29
    assert ("ccyc_locaciones.txt", 1) in paginas
    assert ("ccyc_locaciones.txt", 7) in paginas
    assert ("ley_27737.txt", 1) in paginas
    assert ("guia_inquilino.txt", 3) in paginas
    assert ("contratos/contrato_001.txt", 1) in paginas
    assert ("contratos/contrato_005.txt", 2) in paginas

    for chunk in chunks:
        assert chunk["contenido"].strip()
        assert isinstance(chunk["pagina"], int) and chunk["pagina"] >= 1
        # La ficha estructurada de los contratos no se indexa como normativa
        assert not chunk["contenido"].startswith("id: contrato_")


def test_huella_corpus_detecta_cambios():
    from asesor_alquileres.adapters.outbound.faiss_bm25_retriever import huella_corpus

    chunks = indexar.construir_chunks()
    assert huella_corpus(chunks) == huella_corpus(list(chunks))
    modificado = [*chunks, {"documento": "nuevo.txt", "pagina": 1, "contenido": "otro"}]
    assert huella_corpus(chunks) != huella_corpus(modificado)
