"""Retriever híbrido: FAISS (densa) + BM25 con fusión Reciprocal Rank Fusion (RRF)."""

import hashlib
import json
import os
import pickle
import re
import time
from collections.abc import Callable
from typing import Any

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from asesor_alquileres.application.ports.llm_port import LLMPort
from asesor_alquileres.application.ports.retriever_port import ResultadoBusqueda, RetrieverPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.tracer_nulo import NullTracer


def _tokenizar(texto: str) -> list[str]:
    """Tokenización simple por palabras alfanuméricas en minúsculas (para BM25)."""
    return re.findall(r"\w+", texto.lower())


def huella_corpus(chunks: list[dict[str, Any]]) -> str:
    """Hash estable de los chunks para detectar un corpus o modelo desactualizado."""
    payload = json.dumps(
        [(c["documento"], c["pagina"], c["contenido"]) for c in chunks],
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class FaissBm25Retriever(RetrieverPort):
    def __init__(
        self,
        llm: LLMPort,
        index_dir: str = "data/index",
        k: int = 5,
        rrf_k: int = 60,
        umbral_denso: float = 0.40,
        tracer: TracerPort | None = None,
    ):
        self.llm = llm
        self.index_dir = index_dir
        self.k = k
        self.rrf_k = rrf_k
        # Similitud coseno mínima del mejor candidato denso para considerar que hay
        # evidencia en el corpus (calibrado 2026: golden >=0.61, fuera <=0.27).
        self.umbral_denso = umbral_denso
        self.tracer = tracer or NullTracer()
        self.chunks: list[dict[str, Any]] = []
        self.index: Any = None
        self.bm25: Any = None
        self.meta: dict[str, Any] = {}

    def indexar(self, chunks: list[dict[str, Any]]) -> None:
        """Construye el índice FAISS + BM25 a partir de chunks {contenido, documento, pagina}."""
        self.chunks = chunks
        if not chunks:
            self.index = None
            self.bm25 = None
            return

        # Embeddings densos (uno por chunk; el adaptador LLM decide OpenAI o local)
        vectores = [self.llm.embedding(c["contenido"]) for c in chunks]
        matriz = np.array(vectores, dtype="float32")
        faiss.normalize_L2(matriz)

        self.index = faiss.IndexFlatIP(matriz.shape[1])
        self.index.add(matriz)

        # BM25 sobre los mismos chunks
        corpus_tokens = [_tokenizar(c["contenido"]) for c in chunks]
        self.bm25 = BM25Okapi(corpus_tokens)

        self.meta = {
            "dim": int(matriz.shape[1]),
            "cantidad_chunks": len(chunks),
            "modelo_embedding": getattr(self.llm, "modelo_embed", "desconocido"),
            "huella_corpus": huella_corpus(chunks),
        }

    def esta_cargado(self) -> bool:
        return self.index is not None and self.bm25 is not None and bool(self.chunks)

    def _ranking_denso(self, consulta: str, limite: int) -> list[tuple[int, float]]:
        """Top-`limite` por similitud coseno (FAISS IndexFlatIP sobre vectores normalizados)."""
        if self.index is None:
            return []
        query_emb = self.llm.embedding(consulta)
        if len(query_emb) != self.index.d:
            raise RuntimeError(
                f"Dimensión de embedding inconsistente: consulta={len(query_emb)} "
                f"vs índice={self.index.d}. Reindexá con scripts/indexar.py."
            )
        query_vec = np.array([query_emb], dtype="float32")
        faiss.normalize_L2(query_vec)
        scores, ids = self.index.search(query_vec, min(limite, len(self.chunks)))
        return [(int(i), float(s)) for i, s in zip(ids[0], scores[0]) if i != -1]

    def _ranking_bm25(self, consulta: str, limite: int) -> list[tuple[int, float]]:
        """Top-`limite` por BM25 léxico sobre los tokens de la consulta."""
        if self.bm25 is None:
            return []
        tokens = _tokenizar(consulta)
        scores = self.bm25.get_scores(tokens)
        top = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:limite]
        return [(i, float(scores[i])) for i in top]

    def _resultados(self, ranking: list[tuple[int, float]]) -> list[ResultadoBusqueda]:
        return [
            ResultadoBusqueda(
                contenido=self.chunks[idx]["contenido"],
                documento=self.chunks[idx]["documento"],
                pagina=self.chunks[idx]["pagina"],
                score=score,
            )
            for idx, score in ranking
        ]

    def _buscar_con(
        self,
        consulta: str,
        k: int,
        ranking: Callable[[str, int], list[tuple[int, float]]],
        nombre_traza: str,
    ) -> list[ResultadoBusqueda]:
        """Ejecuta una búsqueda con un ranking concreto y registra su traza."""
        if not self.chunks:
            return []
        k = k or self.k
        t0 = time.perf_counter()
        resultados = self._resultados(ranking(consulta, k))
        self.tracer.registrar_paso(
            nombre_traza,
            (time.perf_counter() - t0) * 1000,
            metadata={"consulta": consulta, "k": k, "resultados": len(resultados)},
        )
        return resultados

    def buscar_denso(self, consulta: str, k: int = 5) -> list[ResultadoBusqueda]:
        """Solo búsqueda densa (FAISS); se usa para comparar contra la híbrida."""
        return self._buscar_con(
            consulta, k, self._ranking_denso, "retriever.buscar_denso"
        )

    def buscar_bm25(self, consulta: str, k: int = 5) -> list[ResultadoBusqueda]:
        """Solo búsqueda léxica BM25; se usa para comparar contra la híbrida."""
        return self._buscar_con(
            consulta, k, self._ranking_bm25, "retriever.buscar_bm25"
        )

    def buscar(self, consulta: str, k: int = 5) -> list[ResultadoBusqueda]:
        if not self.chunks or self.index is None or self.bm25 is None:
            return []

        k = k or self.k
        t0 = time.perf_counter()

        # --- Densa y BM25 (candidatos amplios) + fusión RRF ---
        dense_ranked = self._ranking_denso(consulta, min(k * 3, len(self.chunks)))
        if not dense_ranked or dense_ranked[0][1] < self.umbral_denso:
            # Sin evidencia densa suficiente (p. ej. pregunta fuera del corpus):
            # se devuelve vacío para que el caso de uso responda "no sé" sin llamar al LLM.
            self.tracer.registrar_paso(
                "retriever.buscar",
                0.0,
                metadata={
                    "consulta": consulta,
                    "k": k,
                    "resultados": 0,
                    "sin_evidencia": True,
                    "umbral_denso": self.umbral_denso,
                },
            )
            return []

        bm25_ranked = self._ranking_bm25(consulta, k * 3)
        fused = self._rrf(dense_ranked, bm25_ranked, k=self.rrf_k)[:k]
        resultados = self._resultados(fused)

        self.tracer.registrar_paso(
            "retriever.buscar",
            (time.perf_counter() - t0) * 1000,
            metadata={"consulta": consulta, "k": k, "resultados": len(resultados)},
        )
        return resultados

    def _rrf(
        self,
        ranked_a: list[tuple[int, float]],
        ranked_b: list[tuple[int, float]],
        k: int = 60,
    ) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for rank, (idx, _) in enumerate(ranked_a):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)
        for rank, (idx, _) in enumerate(ranked_b):
            scores[idx] = scores.get(idx, 0) + 1.0 / (k + rank + 1)
        return sorted(scores.items(), key=lambda x: x[1], reverse=True)

    def guardar(self, ruta: str | None = None) -> None:
        """Persiste el índice, los chunks, el BM25 y los metadatos en disco."""
        ruta = ruta or self.index_dir
        os.makedirs(ruta, exist_ok=True)
        if self.index is not None:
            faiss.write_index(self.index, os.path.join(ruta, "faiss.index"))
        with open(os.path.join(ruta, "chunks.pkl"), "wb") as f:
            pickle.dump(self.chunks, f)
        with open(os.path.join(ruta, "bm25.pkl"), "wb") as f:
            pickle.dump(self.bm25, f)
        with open(os.path.join(ruta, "meta.json"), "w", encoding="utf-8") as f:
            json.dump(self.meta, f, ensure_ascii=False, indent=2)

    def cargar(self, ruta: str | None = None) -> bool:
        """Carga el índice desde disco. Devuelve False si no existe (no falla)."""
        ruta = ruta or self.index_dir
        ruta_faiss = os.path.join(ruta, "faiss.index")
        ruta_chunks = os.path.join(ruta, "chunks.pkl")
        ruta_bm25 = os.path.join(ruta, "bm25.pkl")
        if not all(os.path.exists(p) for p in (ruta_faiss, ruta_chunks, ruta_bm25)):
            return False
        self.index = faiss.read_index(ruta_faiss)
        with open(ruta_chunks, "rb") as f:
            self.chunks = pickle.load(f)
        with open(ruta_bm25, "rb") as f:
            self.bm25 = pickle.load(f)
        ruta_meta = os.path.join(ruta, "meta.json")
        if os.path.exists(ruta_meta):
            with open(ruta_meta, encoding="utf-8") as f:
                self.meta = json.load(f)
        else:
            self.meta = {"dim": int(self.index.d), "cantidad_chunks": len(self.chunks)}
        return True
