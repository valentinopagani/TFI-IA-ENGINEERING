"""Fixtures compartidas con adaptadores reales y solo el LLM mockeado.

Cada test obtiene una SQLite temporal importada de los `.txt` versionados, un
índice FAISS+BM25 real construido sobre el corpus, un tracer JSONL real y un
`FakeLLM` determinista sin red. `config` se apunta a esos adaptadores vía
monkeypatch y se reconstruyen los casos de uso con `config.crear_use_cases()`.
"""

import importlib.util
import os

# Evita llamadas externas a LangSmith durante los tests (el tracer del proyecto es local)
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

import pytest
from fastapi.testclient import TestClient

from asesor_alquileres.adapters.inbound.api.main import app
from asesor_alquileres.adapters.outbound.faiss_bm25_retriever import FaissBm25Retriever
from asesor_alquileres.adapters.outbound.importador_txt import importar_datos
from asesor_alquileres.adapters.outbound.sqlite_repository import SqliteRepository
from asesor_alquileres.adapters.outbound.tracer import Tracer
from asesor_alquileres.config import config
from asesor_alquileres.rutas import RAIZ_PROYECTO, ruta_datos_por_defecto
from tests.fakes import FakeLLM

# Con embeddings léxicos el coseno es menor que con embeddings semánticos; el
# gate sigue separando consultas del corpus de las ajenas (que dan ~0).
UMBRAL_DENSO_PRUEBAS = 0.10


def _cargar_indexar():
    ruta = RAIZ_PROYECTO / "scripts" / "indexar.py"
    spec = importlib.util.spec_from_file_location("indexar_script_tests", ruta)
    modulo = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    spec.loader.exec_module(modulo)
    return modulo


importar_script = _cargar_indexar()


@pytest.fixture
def llm():
    return FakeLLM()


@pytest.fixture
def tracer(tmp_path):
    return Tracer(ruta=str(tmp_path / "trazas.jsonl"), habilitado=True)


@pytest.fixture
def repo(tmp_path):
    db_path = str(tmp_path / "datos.db")
    importar_datos(db_path, ruta_datos_por_defecto())
    return SqliteRepository(db_path)


@pytest.fixture(scope="session")
def indice_corpus(tmp_path_factory):
    """Índice real del corpus construido una sola vez por sesión con embeddings falsos."""
    index_dir = tmp_path_factory.mktemp("indice_corpus")
    generador = FaissBm25Retriever(
        llm=FakeLLM(), index_dir=str(index_dir), umbral_denso=UMBRAL_DENSO_PRUEBAS
    )
    generador.indexar(importar_script.construir_chunks())
    generador.guardar()
    return str(index_dir)


@pytest.fixture
def retriever(indice_corpus, tmp_path, llm, tracer):
    index_dir = tmp_path / "indice"
    retriever = FaissBm25Retriever(
        llm=llm,
        index_dir=str(index_dir),
        umbral_denso=UMBRAL_DENSO_PRUEBAS,
        tracer=tracer,
    )
    assert retriever.cargar(indice_corpus) is True
    return retriever


@pytest.fixture
def config_aislado(monkeypatch, repo, llm, retriever, tracer):
    """Deja `config` usando SQLite, corpus/retriever y tracer reales; solo el LLM es falso."""
    monkeypatch.setattr(config, "repository", repo)
    monkeypatch.setattr(config, "llm", llm)
    monkeypatch.setattr(config, "retriever", retriever)
    monkeypatch.setattr(config, "tracer", tracer)
    monkeypatch.setattr(config, "use_cases", config.crear_use_cases())
    monkeypatch.setattr(config, "agente", None)
    monkeypatch.setattr(config, "rag_cargado", True)
    return config


@pytest.fixture
def cliente(config_aislado):
    """TestClient sin lifespan (no toca la base real ni construye el agente real)."""
    return TestClient(app)
