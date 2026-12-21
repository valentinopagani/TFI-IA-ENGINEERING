"""Fixtures compartidas: sustituyen adaptadores en el singleton `config` vía monkeypatch.

`monkeypatch` restaura automáticamente los atributos originales al terminar cada test,
por lo que no hay fuga de estado entre pruebas.
"""

import os

# Evita llamadas externas a LangSmith durante los tests (el tracer del proyecto es local)
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

import pytest
from fastapi.testclient import TestClient

from asesor_alquileres.adapters.inbound.api.main import app
from asesor_alquileres.config import config
from tests.fakes import FakeLLM, FakeRepository, FakeRetriever, FakeTracer


@pytest.fixture
def fake_repo():
    return FakeRepository()


@pytest.fixture
def fake_llm():
    return FakeLLM()


@pytest.fixture
def fake_retriever():
    return FakeRetriever()


@pytest.fixture
def fake_tracer():
    return FakeTracer()


@pytest.fixture
def config_aislado(monkeypatch, fake_repo, fake_llm, fake_retriever, fake_tracer):
    """Deja `config` usando adaptadores falsos y reconstruye los casos de uso.

    Importante: los casos de uso guardan referencias a los adaptadores, por lo que
    después de reemplazarlos hay que llamar a `config.crear_use_cases()`.
    """
    monkeypatch.setattr(config, "repository", fake_repo)
    monkeypatch.setattr(config, "llm", fake_llm)
    monkeypatch.setattr(config, "retriever", fake_retriever)
    monkeypatch.setattr(config, "tracer", fake_tracer)
    monkeypatch.setattr(config, "use_cases", config.crear_use_cases())
    monkeypatch.setattr(config, "agente", None)
    monkeypatch.setattr(config, "rag_cargado", True)
    return config


@pytest.fixture
def cliente(config_aislado):
    """TestClient sin lifespan (no toca la base real ni construye el agente real)."""
    return TestClient(app)
