"""Rutas condicionales del grafo LangGraph."""

from asesor_alquileres.application.use_cases.agent.state import AgentState, Intencion

_INTENCIONES_HERRAMIENTA = (
    Intencion.CALCULAR_COSTO.value,
    Intencion.VERIFICAR_CLAUSULA.value,
    Intencion.AGENDAR_VISITA.value,
)


def ruta_despues_router(state: AgentState) -> str:
    intencion = state.get("intencion", "")
    if intencion == Intencion.CONSULTA_DOCUMENTO.value:
        return "retriever"
    if intencion in _INTENCIONES_HERRAMIENTA:
        return "tools_ejecutor"
    return "responder"


def ruta_despues_tools_ejecutor(state: AgentState) -> str:
    if state.get("requiere_aprobacion"):
        return "human_in_loop"
    return "responder"
