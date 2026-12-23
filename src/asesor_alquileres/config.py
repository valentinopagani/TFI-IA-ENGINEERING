"""Composition root: conecta puertos con adaptadores concretos."""

import os
from typing import TYPE_CHECKING, Any

from dotenv import load_dotenv

from asesor_alquileres.adapters.outbound.faiss_bm25_retriever import FaissBm25Retriever
from asesor_alquileres.adapters.outbound.importador_txt import importar_si_vacio
from asesor_alquileres.adapters.outbound.openai_llm import OpenAILLM
from asesor_alquileres.adapters.outbound.sqlite_repository import SqliteRepository
from asesor_alquileres.adapters.outbound.tracer import Tracer
from asesor_alquileres.application.use_cases.agendar_visita import AgendarVisita
from asesor_alquileres.application.use_cases.calcular_costo_alquiler import (
    CalcularCostoAlquiler,
)
from asesor_alquileres.application.use_cases.contenedor import CasosDeUso
from asesor_alquileres.application.use_cases.resolver_aprobacion import ResolverAprobacion
from asesor_alquileres.application.use_cases.responder_consulta import ResponderConsulta
from asesor_alquileres.application.use_cases.verificar_clausula import VerificarClausula
from asesor_alquileres.rutas import (
    RAIZ_PROYECTO,
    ruta_checkpoints_por_defecto,
    ruta_datos_por_defecto,
    ruta_db_por_defecto,
    ruta_indice_por_defecto,
    ruta_trazas_por_defecto,
)

# La trazabilidad del proyecto es local (data/trazas.jsonl): se desactiva LangSmith
# aunque el .env local lo tenga habilitado, para no enviar consultas a un tercero.
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["LANGSMITH_TRACING"] = "false"

if TYPE_CHECKING:
    from asesor_alquileres.application.use_cases.agent.servicio import AgenteConversacional


def _leer_fallbacks_env() -> list[str] | None:
    """Lee LLM_FALLBACK_MODELS (separados por coma); None si no está definida."""
    env = os.getenv("LLM_FALLBACK_MODELS")
    if env is None:
        return None
    return [modelo.strip() for modelo in env.split(",") if modelo.strip()]


class Config:
    def __init__(
        self,
        db_path: str | None = None,
        ruta_indice: str | None = None,
        ruta_trazas: str | None = None,
        ruta_checkpoints: str | None = None,
    ):
        load_dotenv(RAIZ_PROYECTO / ".env")

        self.db_path = db_path or ruta_db_por_defecto()
        self.ruta_indice = ruta_indice or ruta_indice_por_defecto()
        self.ruta_checkpoints = ruta_checkpoints or ruta_checkpoints_por_defecto()

        habilitado = os.getenv("TRAZAS_HABILITADAS", "true").strip().lower() not in (
            "0",
            "false",
            "no",
        )
        self.tracer = Tracer(
            ruta=ruta_trazas or ruta_trazas_por_defecto(),
            habilitado=habilitado,
        )
        self.llm = OpenAILLM(
            api_key=os.getenv("OPENAI_API_KEY", ""),
            base_url=os.getenv("OPENAI_BASE_URL") or None,
            modelo=os.getenv("LLM_MODEL") or None,
            modelo_embed=os.getenv("EMBEDDING_MODEL") or None,
            tracer=self.tracer,
            fallbacks=_leer_fallbacks_env(),
        )
        self.repository = SqliteRepository(db_path=self.db_path)
        self.retriever = FaissBm25Retriever(
            llm=self.llm, index_dir=self.ruta_indice, tracer=self.tracer
        )

        self.agente: AgenteConversacional | None = None
        self.rag_cargado: bool = False
        self.use_cases: CasosDeUso = self.crear_use_cases()

    def crear_use_cases(self) -> CasosDeUso:
        """Reconstruye los casos de uso a partir de los adaptadores actuales.

        Los casos de uso guardan referencias a los adaptadores inyectados; si se
        reemplazan (p. ej. en tests) hay que volver a llamar a este método.
        """
        return CasosDeUso(
            responder_consulta=ResponderConsulta(
                llm=self.llm, retriever=self.retriever, tracer=self.tracer
            ),
            calcular_costo=CalcularCostoAlquiler(
                repository=self.repository, tracer=self.tracer
            ),
            verificar_clausula=VerificarClausula(
                repository=self.repository,
                retriever=self.retriever,
                llm=self.llm,
                tracer=self.tracer,
            ),
            agendar_visita=AgendarVisita(
                repository=self.repository, approval=self.repository, tracer=self.tracer
            ),
            resolver_aprobacion=ResolverAprobacion(
                repository=self.repository, approval=self.repository, tracer=self.tracer
            ),
        )

    def crear_agente(self, checkpointer: Any | None = None) -> "AgenteConversacional":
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
            checkpointer=checkpointer,
            tracer=self.tracer,
        )
        return AgenteConversacional(grafo, tracer=self.tracer)

    def cargar_rag(self) -> bool:
        self.rag_cargado = self.retriever.cargar()
        return self.rag_cargado

    def inicializar(self) -> dict[str, Any]:
        """Arranque de la app: importa los `.txt` si la DB está vacía, carga índice y agente."""
        datos_importados = importar_si_vacio(self.db_path, ruta_datos_por_defecto())
        self.rag_cargado = self.cargar_rag()
        if self.rag_cargado and hasattr(self.llm, "precalentar"):
            self.llm.precalentar()
        if self.agente is None:
            self.agente = self.crear_agente()
        return {
            "datos_importados": datos_importados,
            "rag_cargado": self.rag_cargado,
            "agente_listo": self.agente is not None,
        }


config = Config()
