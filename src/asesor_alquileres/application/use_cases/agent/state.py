"""Estado del agente LangGraph (persistido por el checkpointer)."""

import operator
from collections.abc import Sequence
from enum import Enum
from typing import Annotated, Any, TypedDict

from langchain_core.messages import BaseMessage


class Intencion(str, Enum):
    """Intenciones que el router puede asignar a una consulta."""

    CONSULTA_DOCUMENTO = "consulta_documento"
    CALCULAR_COSTO = "calcular_costo"
    VERIFICAR_CLAUSULA = "verificar_clausula"
    AGENDAR_VISITA = "agendar_visita"
    SALUDO = "saludo"


class AgentState(TypedDict, total=False):
    # `mensajes` usa un reducer add: cada nodo agrega mensajes sin pisar los anteriores
    mensajes: Annotated[Sequence[BaseMessage], operator.add]
    consulta_original: str
    intencion: str  # valor de Intencion
    parametros: dict[str, Any]
    contexto_rag: list[dict[str, Any]]
    herramienta_a_ejecutar: str | None
    requiere_aprobacion: bool
    id_aprobacion_pendiente: str | None
    respuesta_final: str | None
    citas: list[dict[str, Any]]
