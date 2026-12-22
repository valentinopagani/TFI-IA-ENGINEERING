"""Único doble de prueba: LLM falso determinista (sin red).

El resto de la arquitectura (SQLite, corpus, retriever FAISS+BM25 y tracer JSONL)
se ejercita con implementaciones reales en `tests/conftest.py`.
"""

import hashlib
import math
import re
import unicodedata
from typing import Any

from asesor_alquileres.application.ports.llm_port import LLMPort

DIM_EMBEDDING_FALSO = 8192
_STOPWORDS = {
    "del",
    "las",
    "los",
    "por",
    "para",
    "con",
    "que",
    "una",
    "uno",
    "unos",
    "unas",
    "como",
    "sus",
    "este",
    "esta",
    "estos",
    "estas",
    "son",
    "fue",
    "ser",
}


def _tokens_embedding(texto: str) -> list[str]:
    normalizado = unicodedata.normalize("NFKD", texto.lower())
    sin_acentos = "".join(c for c in normalizado if not unicodedata.combining(c))
    return [
        token
        for token in re.findall(r"[a-z0-9]{3,}", sin_acentos)
        if token not in _STOPWORDS
    ]


class FakeLLM(LLMPort):
    """LLM falso con respuestas encoladas y embeddings léxicos deterministas.

    `generar` nunca sale a la red. `embedding` arma un vector bolsa-de-palabras
    con hashing estable (blake2b), suficiente para ejercitar el índice real
    FAISS+BM25 sin descargar modelos ni depender de un proveedor externo.
    """

    modelo = "fake-model"
    modelo_embed = "fake-embed"
    proveedor = "fake"

    def __init__(
        self,
        respuestas: list[str] | None = None,
        respuesta: str = "Respuesta de prueba [ccyc_locaciones.txt, p. 2].",
    ):
        self.respuestas = list(respuestas or [])
        self.respuesta = respuesta
        self.llamadas: list[dict[str, Any]] = []

    def generar(
        self, mensajes: list[dict[str, str]], temperatura: float = 0.0
    ) -> str:
        self.llamadas.append(
            {"mensajes": mensajes, "temperatura": temperatura}
        )
        if self.respuestas:
            return self.respuestas.pop(0)
        return self.respuesta

    def embedding(self, texto: str) -> list[float]:
        vector = [0.0] * DIM_EMBEDDING_FALSO
        for token in _tokens_embedding(texto):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
            indice = int.from_bytes(digest[:4], "big") % DIM_EMBEDDING_FALSO
            vector[indice] += 1.0
        norma = math.sqrt(sum(valor * valor for valor in vector))
        if norma == 0.0:
            return vector
        return [valor / norma for valor in vector]
