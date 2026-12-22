"""Tests unitarios del adaptador LLM: detección de proveedor, fallbacks y costos (sin red)."""

from types import SimpleNamespace

import httpx
import pytest
from openai import APIStatusError

from asesor_alquileres.adapters.outbound.openai_llm import (
    FALLBACKS_OPENROUTER_POR_DEFECTO,
    MODELO_OPENROUTER_POR_DEFECTO,
    OpenAILLM,
)
from asesor_alquileres.adapters.outbound.tracer import Tracer
from asesor_alquileres.application.costos import (
    calcular_costo_embedding,
    calcular_costo_llm,
)
from tests.utilidades import leer_eventos


def _respuesta(contenido="ok", prompt_tokens=10, completion_tokens=5):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=contenido))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens, completion_tokens=completion_tokens
        ),
    )


def _status_error(codigo: int) -> APIStatusError:
    request = httpx.Request(
        "POST", "https://openrouter.ai/api/v1/chat/completions"
    )
    response = httpx.Response(codigo, request=request)
    return APIStatusError(f"error {codigo}", response=response, body=None)


class _CompletionsFalso:
    def __init__(self, respuestas):
        self.respuestas = list(respuestas)
        self.modelos = []

    def create(self, **kwargs):
        self.modelos.append(kwargs["model"])
        siguiente = self.respuestas.pop(0)
        if isinstance(siguiente, Exception):
            raise siguiente
        return siguiente


class _ClienteFalso:
    def __init__(self, respuestas):
        self.chat = SimpleNamespace(completions=_CompletionsFalso(respuestas))


def _limpiar_env(monkeypatch):
    for var in (
        "OPENAI_BASE_URL",
        "LLM_MODEL",
        "LLM_FALLBACK_MODELS",
        "EMBEDDING_MODEL",
    ):
        monkeypatch.delenv(var, raising=False)


def test_detecta_openrouter_y_usa_modelo_gratuito_por_defecto(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(api_key="sk-or-v1-clave-de-prueba")
    assert llm.es_openrouter is True
    assert llm.proveedor == "openrouter"
    assert llm.base_url == "https://openrouter.ai/api/v1"
    assert llm.modelo == MODELO_OPENROUTER_POR_DEFECTO
    assert sorted(llm.fallbacks) == sorted(FALLBACKS_OPENROUTER_POR_DEFECTO)
    assert llm._embedder is not None  # embeddings locales para OpenRouter


def test_openai_directo_no_usa_fallbacks_ni_embeddings_locales(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(
        api_key="sk-clave-de-prueba", base_url="https://api.openai.com/v1"
    )
    assert llm.es_openrouter is False
    assert llm.proveedor == "openai"
    assert llm.modelo == "gpt-4o-mini"
    assert llm.fallbacks == []
    assert llm._embedder is None


def test_parametros_explicitos_definen_modelo_y_fallbacks(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(
        api_key="sk-or-v1-clave-de-prueba",
        modelo="modelo/a:free",
        fallbacks=["modelo/b:free", "modelo/c:free", "modelo/a:free"],
    )
    assert llm.modelo == "modelo/a:free"
    assert llm.fallbacks == ["modelo/b:free", "modelo/c:free"]


def test_generar_usa_fallback_ante_rate_limit_y_traza_modelo_real(
    monkeypatch, tmp_path
):
    _limpiar_env(monkeypatch)
    tracer = Tracer(ruta=str(tmp_path / "trazas.jsonl"))
    llm = OpenAILLM(api_key="sk-or-v1-clave-de-prueba", tracer=tracer)
    cliente = _ClienteFalso(
        [_status_error(429), _respuesta("respuesta de fallback", 12, 7)]
    )
    llm.client = cliente

    salida = llm.generar([{"role": "user", "content": "hola"}], temperatura=0.0)

    assert salida == "respuesta de fallback"
    assert cliente.chat.completions.modelos == [
        MODELO_OPENROUTER_POR_DEFECTO,
        FALLBACKS_OPENROUTER_POR_DEFECTO[0],
    ]
    eventos = leer_eventos(tracer.ruta)
    assert len(eventos) == 1
    paso = eventos[0]
    assert paso["nombre"] == "llm.generar"
    assert paso["tokens_entrada"] == 12
    assert paso["tokens_salida"] == 7
    assert paso["metadata"]["fallback"] is True
    assert paso["metadata"]["modelo"] == FALLBACKS_OPENROUTER_POR_DEFECTO[0]
    assert paso["metadata"]["proveedor"] == "openrouter"


def test_generar_reintenta_si_contenido_vacio(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(api_key="sk-or-v1-clave-de-prueba")
    cliente = _ClienteFalso([_respuesta(""), _respuesta("contenido ok")])
    llm.client = cliente
    assert (
        llm.generar([{"role": "user", "content": "hola"}], temperatura=0.0)
        == "contenido ok"
    )
    assert len(cliente.chat.completions.modelos) == 2


def test_generar_no_reintenta_ante_error_400(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(api_key="sk-or-v1-clave-de-prueba")
    cliente = _ClienteFalso(
        [_status_error(400), _respuesta("no deberia llegar")]
    )
    llm.client = cliente
    with pytest.raises(APIStatusError):
        llm.generar([{"role": "user", "content": "hola"}], temperatura=0.0)
    assert len(cliente.chat.completions.modelos) == 1


def test_generar_falla_si_todos_los_modelos_fallan(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(api_key="sk-or-v1-clave-de-prueba")
    total = 1 + len(llm.fallbacks)
    cliente = _ClienteFalso([_status_error(429) for _ in range(total)])
    llm.client = cliente
    with pytest.raises(APIStatusError):
        llm.generar([{"role": "user", "content": "hola"}], temperatura=0.0)
    assert len(cliente.chat.completions.modelos) == total


def test_generar_sin_api_key_falla_con_mensaje_claro(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(api_key="")
    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        llm.generar([{"role": "user", "content": "hola"}], temperatura=0.0)


def test_costo_estimado_gpt4o_mini(monkeypatch):
    _limpiar_env(monkeypatch)
    assert calcular_costo_llm("gpt-4o-mini", 1000, 1000) == pytest.approx(
        0.00015 + 0.0006
    )
    assert calcular_costo_llm("modelo/gratuito:free", 1000, 1000) == 0.0
    assert calcular_costo_embedding(
        "text-embedding-3-small", 1000
    ) == pytest.approx(0.00002)


def test_embedding_en_openrouter_delega_en_embedder_local(monkeypatch):
    _limpiar_env(monkeypatch)
    llm = OpenAILLM(api_key="sk-or-v1-clave-de-prueba")

    class _EmbedderFalso:
        def __init__(self):
            self.textos = []

        def embedding(self, texto):
            self.textos.append(texto)
            return [0.1, 0.2, 0.3]

    embedder = _EmbedderFalso()
    llm._embedder = embedder
    assert llm.embedding("depósito en garantía") == [0.1, 0.2, 0.3]
    assert embedder.textos == ["depósito en garantía"]
