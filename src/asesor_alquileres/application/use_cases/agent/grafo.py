"""Grafo LangGraph del agente: estado, nodos, ruteo condicional y checkpointer."""

import time
from collections.abc import Callable
from functools import wraps
from typing import Any

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from asesor_alquileres.application.ports.llm_port import LLMPort
from asesor_alquileres.application.ports.retriever_port import RetrieverPort
from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.tracer_nulo import NullTracer
from asesor_alquileres.application.use_cases.agent.nodes import (
    nodo_human_in_loop,
    nodo_responder,
    nodo_retriever,
    nodo_router,
    nodo_tools_ejecutor,
)
from asesor_alquileres.application.use_cases.agent.routes import (
    ruta_despues_router,
    ruta_despues_tools_ejecutor,
)
from asesor_alquileres.application.use_cases.agent.state import AgentState
from asesor_alquileres.application.use_cases.contenedor import CasosDeUso


def _metadata_nodo(state: AgentState, resultado: dict[str, Any] | None) -> dict[str, Any]:
    """Resumen breve para la traza de cada nodo (el tracer enmascara PII)."""
    meta: dict[str, Any] = {}
    # El resultado del nodo tiene prioridad: el router actualiza la intención del turno.
    intencion = (resultado or {}).get("intencion") or state.get("intencion")
    if intencion:
        meta["intencion"] = intencion
    if resultado:
        if "contexto_rag" in resultado:
            meta["resultados"] = len(resultado["contexto_rag"] or [])
        if "citas" in resultado:
            meta["citas"] = len(resultado["citas"] or [])
        if resultado.get("herramienta_a_ejecutar"):
            meta["herramienta"] = resultado["herramienta_a_ejecutar"]
        if "requiere_aprobacion" in resultado:
            meta["requiere_aprobacion"] = bool(resultado["requiere_aprobacion"])
    return meta


def _con_traza(
    nombre: str,
    funcion: Callable[[AgentState], dict[str, Any]],
    tracer: TracerPort,
) -> Any:
    """Envuelve un nodo para medir su latencia y registrar un paso en el tracer."""

    @wraps(funcion)
    def _nodo(state: AgentState) -> dict[str, Any]:
        t0 = time.perf_counter()
        resultado = funcion(state)
        tracer.registrar_paso(
            f"agente.{nombre}",
            (time.perf_counter() - t0) * 1000,
            metadata=_metadata_nodo(state, resultado),
        )
        return resultado

    return _nodo


def crear_grafo(
    use_cases: CasosDeUso,
    llm: LLMPort,
    retriever: RetrieverPort,
    checkpointer: Any | None = None,
    tracer: TracerPort | None = None,
):
    """Construye y compila el grafo del agente.

    Si no se pasa checkpointer se usa MemorySaver (útil en tests); en producción
    `config.py` inyecta un SqliteSaver para persistir el estado por `thread_id`.
    """
    tracer_efectivo = tracer or NullTracer()
    grafo = StateGraph(AgentState)

    grafo.add_node(
        "router", _con_traza("router", lambda state: nodo_router(state, llm), tracer_efectivo)
    )
    grafo.add_node(
        "retriever",
        _con_traza("retriever", lambda state: nodo_retriever(state, retriever), tracer_efectivo),
    )
    grafo.add_node(
        "tools_ejecutor",
        _con_traza(
            "tools_ejecutor",
            lambda state: nodo_tools_ejecutor(state, use_cases),
            tracer_efectivo,
        ),
    )
    grafo.add_node(
        "human_in_loop",
        _con_traza(
            "human_in_loop", lambda state: nodo_human_in_loop(state), tracer_efectivo
        ),
    )
    grafo.add_node(
        "responder",
        _con_traza("responder", lambda state: nodo_responder(state, llm), tracer_efectivo),
    )

    grafo.add_edge(START, "router")
    grafo.add_conditional_edges(
        "router",
        ruta_despues_router,
        {
            "retriever": "retriever",
            "tools_ejecutor": "tools_ejecutor",
            "responder": "responder",
        },
    )
    grafo.add_edge("retriever", "responder")
    grafo.add_conditional_edges(
        "tools_ejecutor",
        ruta_despues_tools_ejecutor,
        {"human_in_loop": "human_in_loop", "responder": "responder"},
    )
    grafo.add_edge("human_in_loop", "responder")
    grafo.add_edge("responder", END)

    return grafo.compile(checkpointer=checkpointer or MemorySaver())
