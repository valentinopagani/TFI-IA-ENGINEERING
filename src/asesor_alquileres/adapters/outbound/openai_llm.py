"""Adaptador LLM sobre API compatible con OpenAI (OpenAI u OpenRouter).

- Generación: `client.chat.completions.create` con límite de tokens de salida.
- OpenRouter: por defecto usa un modelo gratuito (`:free`) y, si el proveedor
  responde 429/402/404/5xx o contenido vacío, reintenta con modelos de fallback.
- Embeddings: API de OpenAI si el proveedor es OpenAI; si es OpenRouter (no tiene
  endpoint de embeddings) se delega en `LocalEmbeddings` (ONNX multilingüe).
- Trazabilidad: registra cada llamada (latencia, tokens y costo estimado) en el Tracer.
"""

import os
import time
from typing import Any, cast

from openai import APIStatusError, OpenAI

from asesor_alquileres.adapters.outbound.local_embeddings import (
    MODELO_LOCAL_POR_DEFECTO,
    LocalEmbeddings,
)
from asesor_alquileres.application.ports.llm_port import LLMPort
from asesor_alquileres.application.ports.tracer_port import TracerPort

# Precio en USD por cada 1000 tokens (entrada, salida)
PRECIOS_POR_1000 = {
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4.1-mini": (0.0004, 0.0016),
}

# Modelos gratuitos de OpenRouter (no requieren créditos; los :free cuestan 0 USD)
MODELO_OPENROUTER_POR_DEFECTO = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning:free"
FALLBACKS_OPENROUTER_POR_DEFECTO = (
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3.5-lightning:free",
    "liquid/lfm-3-1.7b:free",
)
# Códigos de error en los que tiene sentido probar otro modelo
_CODIGOS_CON_FALLBACK = (402, 404, 429, 500, 502, 503, 504)


class OpenAILLM(LLMPort):
    def __init__(
        self,
        api_key: str,
        modelo: str | None = None,
        modelo_embed: str | None = None,
        base_url: str | None = None,
        tracer: TracerPort | None = None,
        max_tokens: int = 2000,
    ):
        base_url = base_url or os.getenv("OPENAI_BASE_URL") or None
        if not base_url and api_key.startswith("sk-or-"):
            # Clave de OpenRouter: se usa su API compatible con OpenAI
            base_url = "https://openrouter.ai/api/v1"
        self.base_url = base_url
        self.es_openrouter = bool(base_url and "openrouter" in base_url)
        self.client = OpenAI(api_key=api_key, base_url=base_url) if api_key else None

        modelo_por_defecto = (
            MODELO_OPENROUTER_POR_DEFECTO if self.es_openrouter else "gpt-4o-mini"
        )
        self.modelo = modelo or os.getenv("LLM_MODEL") or modelo_por_defecto
        self.modelo_activo = self.modelo
        self.fallbacks = self._leer_fallbacks() if self.es_openrouter else []
        self.max_tokens = max_tokens
        self.tracer = tracer

        modelo_embed_env = os.getenv("EMBEDDING_MODEL")
        if self.es_openrouter:
            self.modelo_embed = modelo_embed_env or MODELO_LOCAL_POR_DEFECTO
            self._embedder: LocalEmbeddings | None = LocalEmbeddings(
                modelo=self.modelo_embed, tracer=tracer
            )
        else:
            self.modelo_embed = modelo_embed_env or modelo_embed or "text-embedding-3-small"
            self._embedder = None

    def _leer_fallbacks(self) -> list[str]:
        """Lee LLM_FALLBACK_MODELS (separados por coma); si no está, usa los gratuitos."""
        env = os.getenv("LLM_FALLBACK_MODELS")
        if env is None:
            candidatos = list(FALLBACKS_OPENROUTER_POR_DEFECTO)
        else:
            candidatos = [m.strip() for m in env.split(",") if m.strip()]
        return [m for m in candidatos if m != self.modelo]

    @property
    def proveedor(self) -> str:
        return "openrouter" if self.es_openrouter else "openai"

    def _costo(self, modelo: str, tokens_entrada: int, tokens_salida: int) -> float:
        base = modelo.split("/")[-1]
        p_in, p_out = PRECIOS_POR_1000.get(base, (0.0, 0.0))
        return (tokens_entrada / 1000) * p_in + (tokens_salida / 1000) * p_out

    def _cliente(self) -> OpenAI:
        if self.client is None:
            raise RuntimeError(
                "Falta OPENAI_API_KEY: configurá una clave válida en .env para usar el LLM."
            )
        return self.client

    def generar(self, mensajes: list[dict[str, str]], temperatura: float) -> str:
        cliente = self._cliente()
        candidatos = [self.modelo, *self.fallbacks]
        ultimo_error: Exception | None = None

        for indice, modelo in enumerate(candidatos):
            hay_fallback = indice + 1 < len(candidatos)
            t0 = time.perf_counter()
            try:
                respuesta = cliente.chat.completions.create(
                    model=modelo,
                    messages=cast(Any, mensajes),
                    temperature=temperatura,
                    max_tokens=self.max_tokens,
                )
            except APIStatusError as exc:
                ultimo_error = exc
                if exc.status_code in _CODIGOS_CON_FALLBACK and hay_fallback:
                    continue
                raise

            contenido = respuesta.choices[0].message.content or ""
            if not contenido.strip():
                # Algunos modelos de razonamiento devuelven content vacío si agotan tokens
                if hay_fallback:
                    continue
                raise RuntimeError("El LLM devolvió una respuesta vacía.")

            latencia_ms = (time.perf_counter() - t0) * 1000
            uso = respuesta.usage
            tokens_entrada = int(uso.prompt_tokens) if uso else 0
            tokens_salida = int(uso.completion_tokens) if uso else 0
            costo = self._costo(modelo, tokens_entrada, tokens_salida)
            self.modelo_activo = modelo
            if self.tracer:
                self.tracer.registrar_paso(
                    "llm.generar",
                    latencia_ms,
                    tokens_entrada=tokens_entrada,
                    tokens_salida=tokens_salida,
                    costo_usd=costo,
                    metadata={
                        "modelo": modelo,
                        "modelo_solicitado": self.modelo,
                        "proveedor": self.proveedor,
                        "fallback": indice > 0,
                    },
                )
            return contenido

        raise ultimo_error or RuntimeError("El LLM no devolvió respuesta.")

    def embedding(self, texto: str) -> list[float]:
        if self._embedder is not None:
            return self._embedder.embedding(texto)

        cliente = self._cliente()
        t0 = time.perf_counter()
        respuesta = cliente.embeddings.create(model=self.modelo_embed, input=[texto])
        latencia_ms = (time.perf_counter() - t0) * 1000
        tokens = int(respuesta.usage.total_tokens) if getattr(respuesta, "usage", None) else 0
        if self.tracer:
            self.tracer.registrar_paso(
                "llm.embedding",
                latencia_ms,
                tokens_entrada=tokens,
                costo_usd=(tokens / 1000) * 0.00002,
                metadata={"modelo": self.modelo_embed, "proveedor": self.proveedor},
            )
        return [float(x) for x in respuesta.data[0].embedding]

    def precalentar(self) -> None:
        """Precarga el embedder local (OpenRouter) para que la primera consulta no pague el arranque."""
        if self._embedder is not None:
            self._embedder.embedding("calentamiento")
