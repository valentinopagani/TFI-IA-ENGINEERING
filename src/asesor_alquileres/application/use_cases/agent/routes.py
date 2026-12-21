"""Rutas condicionales del grafo LangGraph."""


def ruta_despues_router(state) -> str:
    intencion = state.get("intencion", "")
    if intencion == "consulta_documento":
        return "retriever"
    if intencion in ("calcular_costo", "verificar_clausula", "agendar_visita"):
        return "tools_ejecutor"
    return "responder"


def ruta_despues_tools_ejecutor(state) -> str:
    if state.get("requiere_aprobacion"):
        return "human_in_loop"
    return "responder"


def ruta_despues_human_in_loop(state) -> str:
    # Tras registrar la solicitud de aprobación siempre se responde al usuario.
    return "responder"
