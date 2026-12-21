"""Composition root: conecta puertos con adaptadores concretos."""

import os
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

from asesor_alquileres.adapters.outbound.faiss_bm25_retriever import FaissBm25Retriever
from asesor_alquileres.adapters.outbound.openai_llm import OpenAILLM
from asesor_alquileres.adapters.outbound.seed_data import sembrar_si_vacia
from asesor_alquileres.adapters.outbound.sqlite_repository import SqliteRepository
from asesor_alquileres.adapters.outbound.tracer import Tracer
from asesor_alquileres.application.use_cases.agendar_visita import AgendarVisita
from asesor_alquileres.application.use_cases.calcular_costo_alquiler import CalcularCostoAlquiler
from asesor_alquileres.application.use_cases.resolver_aprobacion import ResolverAprobacion
from asesor_alquileres.application.use_cases.responder_consulta import ResponderConsulta
from asesor_alquileres.application.use_cases.verificar_clausula import VerificarClausula

RAIZ_PROYECTO = Path(__file__).resolve().parents[2]


class Config:
    def __init__(
        self,
        db_path: str | None = None,
        ruta_indice: str | None = None,
        ruta_trazas: str | None = None,
        ruta_checkpoints: str | None = None,
    ):
        load_dotenv(RAIZ_PROYECTO / ".env")

        self.raiz = RAIZ_PROYECTO
        self.db_path = db_path or os.getenv("DB_PATH") or str(RAIZ_PROYECTO / "data" / "datos.db")
        self.ruta_indice = ruta_indice or str(RAIZ_PROYECTO / "data" / "index")
        self.ruta_checkpoints = ruta_checkpoints or str(
            RAIZ_PROYECTO / "data" / "checkpoints.db"
        )

        habilitado = os.getenv("TRAZAS_HABILITADAS", "true").strip().lower() not in (
            "0", "false", "no",
        )
        self.tracer = Tracer(
            ruta=ruta_trazas or str(RAIZ_PROYECTO / "data" / "trazas.jsonl"),
            habilitado=habilitado,
        )
        self.llm = OpenAILLM(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            modelo=os.getenv("LLM_MODEL") or None,
            modelo_embed=os.getenv("EMBEDDING_MODEL") or None,
            tracer=self.tracer,
        )
        self.repository = SqliteRepository(db_path=self.db_path)
        self.retriever = FaissBm25Retriever(
            llm=self.llm, index_dir=self.ruta_indice, tracer=self.tracer
        )

        self.agente: Any = None
        self.rag_cargado: bool = False
        self.use_cases: dict[str, Any] = self.crear_use_cases()

    def crear_use_cases(self) -> dict[str, Any]:
        """Reconstruye los casos de uso a partir de los adaptadores actuales.

        Los casos de uso guardan referencias a los adaptadores inyectados; si se
        reemplazan (p. ej. en tests) hay que volver a llamar a este método.
        """
        return {
            "responder_consulta": ResponderConsulta(
                llm=self.llm, retriever=self.retriever, tracer=self.tracer
            ),
            "calcular_costo": CalcularCostoAlquiler(
                repository=self.repository, tracer=self.tracer
            ),
            "verificar_clausula": VerificarClausula(
                repository=self.repository,
                retriever=self.retriever,
                llm=self.llm,
                tracer=self.tracer,
            ),
            "agendar_visita": AgendarVisita(
                repository=self.repository, approval=self.repository, tracer=self.tracer
            ),
            "resolver_aprobacion": ResolverAprobacion(
                repository=self.repository, approval=self.repository, tracer=self.tracer
            ),
        }

    def crear_agente(self, checkpointer: Any | None = None):
        """Compila el grafo LangGraph con su checkpointer (SQLite por defecto)."""
        from asesor_alquileres.application.use_cases.agent.grafo import crear_grafo
        from asesor_alquileres.application.use_cases.agent.servicio import AgenteConversacional

        if checkpointer is None:
            import sqlite3

            from langgraph.checkpoint.sqlite import SqliteSaver

            os.makedirs(os.path.dirname(os.path.abspath(self.ruta_checkpoints)), exist_ok=True)
            conexion = sqlite3.connect(self.ruta_checkpoints, check_same_thread=False)
            checkpointer = SqliteSaver(conexion)
            checkpointer.setup()

        grafo = crear_grafo(
            self.use_cases,
            self.llm,
            self.retriever,
            self.repository,
            checkpointer=checkpointer,
            tracer=self.tracer,
        )
        return AgenteConversacional(grafo, tracer=self.tracer)

    def cargar_rag(self) -> bool:
        self.rag_cargado = self.retriever.cargar()
        return self.rag_cargado

    def inicializar(self) -> dict[str, Any]:
        """Arranque de la app: siembra la DB si está vacía, carga el índice y el agente."""
        datos_sembrados = sembrar_si_vacia(self.db_path)
        self.rag_cargado = self.cargar_rag()
        if self.rag_cargado and hasattr(self.llm, "precalentar"):
            self.llm.precalentar()
        if self.agente is None:
            self.agente = self.crear_agente()
        return {
            "datos_sembrados": datos_sembrados,
            "rag_cargado": self.rag_cargado,
            "agente_listo": self.agente is not None,
        }


config = Config()
