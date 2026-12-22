"""Tests unitarios del retriever híbrido FAISS+BM25 (LLM falso, tracer real en tmp)."""

import pytest

from asesor_alquileres.adapters.outbound.faiss_bm25_retriever import FaissBm25Retriever
from asesor_alquileres.adapters.outbound.tracer import Tracer
from tests.fakes import DIM_EMBEDDING_FALSO, FakeLLM
from tests.utilidades import leer_eventos

CHUNKS = [
    {
        "contenido": "El deposito en garantia no puede deducirse del ultimo mes",
        "documento": "ccyc_locaciones.txt",
        "pagina": 2,
    },
    {
        "contenido": "Las expensas extraordinarias son a cargo del propietario",
        "documento": "reglamento_expensas.txt",
        "pagina": 1,
    },
    {
        "contenido": "El contrato de vivienda dura minimo tres anos",
        "documento": "ccyc_locaciones.txt",
        "pagina": 3,
    },
]


def _retriever(tmp_path):
    tracer = Tracer(ruta=str(tmp_path / "trazas.jsonl"))
    r = FaissBm25Retriever(
        llm=FakeLLM(),
        index_dir=str(tmp_path / "indice"),
        umbral_denso=0.08,
        tracer=tracer,
    )
    r.indexar(CHUNKS)
    r.guardar()
    return r, tracer


def test_indexar_vacio_no_habilita_busqueda():
    r = FaissBm25Retriever(llm=FakeLLM())
    r.indexar([])
    assert r.esta_cargado() is False
    assert r.buscar("hola") == []
    assert r.buscar_denso("hola") == []
    assert r.buscar_bm25("hola") == []


def test_buscar_denso_bm25_e_hibrido_devuelven_resultados(tmp_path):
    r, tracer = _retriever(tmp_path)
    assert r.esta_cargado() is True

    denso = r.buscar_denso("deposito en garantia", k=2)
    bm25 = r.buscar_bm25("expensas extraordinarias propietario", k=2)
    hibrido = r.buscar("deposito en garantia", k=5)

    assert len(denso) == 2
    assert len(bm25) == 2
    assert len(hibrido) == 3
    assert all(isinstance(x.score, float) for x in hibrido)
    # El documento con coincidencia léxica aparece primero en BM25
    assert bm25[0].documento == "reglamento_expensas.txt"
    eventos = leer_eventos(tracer.ruta)
    assert {p["nombre"] for p in eventos} == {
        "retriever.buscar_denso",
        "retriever.buscar_bm25",
        "retriever.buscar",
    }


def test_guardar_y_cargar_indice(tmp_path):
    _retriever(tmp_path)
    r2 = FaissBm25Retriever(
        llm=FakeLLM(), index_dir=str(tmp_path / "indice"), umbral_denso=0.08
    )
    assert r2.cargar() is True
    assert r2.esta_cargado() is True
    assert len(r2.buscar("contrato vivienda tres anos", k=3)) == 3
    assert r2.meta["dim"] == DIM_EMBEDDING_FALSO


def test_cargar_sin_indice_devuelve_false(tmp_path):
    r = FaissBm25Retriever(
        llm=FakeLLM(), index_dir=str(tmp_path / "no_existe")
    )
    assert r.cargar() is False
    assert r.esta_cargado() is False


def test_dimension_inconsistente_falla_con_mensaje_claro(tmp_path):
    r, _ = _retriever(tmp_path)

    class LLMDimCambiada(FakeLLM):
        def embedding(self, texto):
            return [1.0, 2.0]

    r.llm = LLMDimCambiada()
    with pytest.raises(RuntimeError, match="Dimensión de embedding inconsistente"):
        r.buscar("consulta")


def test_buscar_sin_evidencia_densa_devuelve_vacio(tmp_path):
    """Con umbral inalcanzable, el híbrido no devuelve contexto (pregunta fuera del corpus)."""
    tracer = Tracer(ruta=str(tmp_path / "trazas.jsonl"))
    r = FaissBm25Retriever(
        llm=FakeLLM(),
        index_dir=str(tmp_path / "indice"),
        umbral_denso=1.01,
        tracer=tracer,
    )
    r.indexar(CHUNKS)

    assert r.buscar("receta de tortilla de papas", k=5) == []
    # Los rankings crudos siguen disponibles para comparar métodos.
    assert len(r.buscar_denso("deposito en garantia", k=2)) == 2
    assert len(r.buscar_bm25("deposito en garantia", k=2)) == 2
    paso = [p for p in leer_eventos(tracer.ruta) if p["nombre"] == "retriever.buscar"][-1]
    assert paso["metadata"]["sin_evidencia"] is True
