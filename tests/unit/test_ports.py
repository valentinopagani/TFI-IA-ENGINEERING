"""Tests de los puertos de aplicación (interfaces, sin red)."""

import pytest

from asesor_alquileres.application.ports.approval_port import ApprovalPort
from asesor_alquileres.application.ports.llm_port import LLMPort
from asesor_alquileres.application.ports.repository_port import RepositoryPort
from asesor_alquileres.application.ports.retriever_port import ResultadoBusqueda, RetrieverPort
from asesor_alquileres.application.ports.tracer_port import TracerPort


def test_llm_port_es_abstracta():
    with pytest.raises(TypeError):
        LLMPort()


def test_retriever_port_es_abstracta():
    with pytest.raises(TypeError):
        RetrieverPort()


def test_repositorio_port_es_abstracta():
    with pytest.raises(TypeError):
        RepositoryPort()


def test_approval_port_es_abstracta():
    with pytest.raises(TypeError):
        ApprovalPort()


def test_tracer_port_es_abstracta():
    with pytest.raises(TypeError):
        TracerPort()


def test_resultado_busqueda_campos():
    r = ResultadoBusqueda(contenido="hola", documento="doc.txt", pagina=1, score=0.5)
    assert r.documento == "doc.txt"
    assert r.pagina == 1
