"""Nodos del grafo LangGraph: router, retriever, tools_ejecutor, human_in_loop, responder."""

import json
import re
from datetime import datetime
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage

from asesor_alquileres.application.ports.llm_port import LLMPort
from asesor_alquileres.application.ports.retriever_port import RetrieverPort
from asesor_alquileres.application.use_cases.agent.state import AgentState, Intencion
from asesor_alquileres.application.use_cases.contenedor import CasosDeUso
from asesor_alquileres.application.use_cases.prompts import (
    MENSAJE_SIN_INFORMACION_AGENTE,
    construir_mensajes_rag,
    formatear_contexto,
)
from asesor_alquileres.domain.errors import DomainError

INTENCIONES_VALIDAS: tuple[Intencion, ...] = tuple(Intencion)
_VALORES_INTENCION = tuple(intencion.value for intencion in INTENCIONES_VALIDAS)


def _limpiar_json(texto: str) -> str:
    """Quita fences de markdown y recorta al primer objeto JSON encontrado."""
    texto = re.sub(r"```(?:json)?", "", texto).replace("```", "").strip()
    inicio = texto.find("{")
    fin = texto.rfind("}")
    if inicio != -1 and fin != -1 and fin > inicio:
        return texto[inicio : fin + 1]
    return texto


def _parsear_clasificacion(texto: str) -> tuple[str, dict[str, Any]]:
    """Extrae intención y parámetros del JSON que devuelve el router; si falla, usa heurística."""
    try:
        datos = json.loads(_limpiar_json(texto))
    except (json.JSONDecodeError, TypeError, ValueError):
        datos = None
    if isinstance(datos, dict):
        intencion = str(datos.get("intencion", "")).strip().lower()
        parametros = datos.get("parametros") or {}
        if intencion in _VALORES_INTENCION and isinstance(parametros, dict):
            return intencion, parametros

    plano = texto.lower()
    for intencion in INTENCIONES_VALIDAS:
        if intencion.value in plano:
            return intencion.value, {}
    if "costo" in plano or "alquiler mensual" in plano:
        return Intencion.CALCULAR_COSTO.value, {}
    if "clausula" in plano or "cláusula" in plano:
        return Intencion.VERIFICAR_CLAUSULA.value, {}
    if "visita" in plano:
        return Intencion.AGENDAR_VISITA.value, {}
    if plano.strip() in ("hola", "buenas", "buen dia", "buenos dias", "hey"):
        return Intencion.SALUDO.value, {}
    return Intencion.CONSULTA_DOCUMENTO.value, {}


def nodo_router(state: AgentState, llm: LLMPort) -> dict[str, Any]:
    """Clasifica la intención del usuario y extrae parámetros estructurados."""
    consulta = state.get("consulta_original", "")
    prompt = (
        "Clasifica la intención del usuario en UNA de estas categorías:\n"
        "- consulta_documento: preguntas generales sobre derechos, obligaciones, leyes, "
        "expensas, depósito, ajustes, etc. (por ejemplo: '¿Puedo deducir el depósito?', "
        "'¿Quién paga las expensas?').\n"
        "- calcular_costo: pide el costo mensual de un inmueble concreto (menciona un "
        "inmueble_NNN o pide calcular/estimar el costo de un alquiler).\n"
        "- verificar_clausula: pide evaluar si una cláusula contractual concreta es "
        "válida/aplicable (suele incluir el texto de la cláusula o decir 'es válida esta "
        "cláusula').\n"
        "- agendar_visita: quiere visitar, agendar o reservar una visita a un inmueble.\n"
        "- saludo: saludo o cortesía sin consulta.\n"
        "Devuelve SOLO un JSON con esta forma: "
        '{"intencion": "<categoria>", "parametros": {}}.\n'
        "Incluye en parametros solo los datos que el usuario mencionó explícitamente: "
        "inmueble_id, contrato_id, texto_clausula, solicitante_id, fecha_propuesta (ISO 8601)."
    )
    mensajes = [
        {"rol": "sistema", "contenido": prompt},
        {"rol": "usuario", "contenido": consulta},
    ]
    clasificacion = llm.generar(mensajes, temperatura=0.0)
    intencion, parametros_llm = _parsear_clasificacion(clasificacion)

    # Los parámetros explícitos que manda el cliente tienen prioridad sobre lo inferido
    parametros_previos = state.get("parametros") or {}
    parametros = {**parametros_llm}
    for clave, valor in parametros_previos.items():
        if valor is not None:
            parametros[clave] = valor

    return {
        "intencion": intencion,
        "parametros": parametros,
        "mensajes": [HumanMessage(content=consulta)],
    }


def nodo_retriever(state: AgentState, retriever: RetrieverPort) -> dict[str, Any]:
    """Ejecuta búsqueda híbrida y guarda el contexto con citas."""
    resultados = retriever.buscar(state["consulta_original"], k=5)
    contexto = [
        {
            "documento": r.documento,
            "pagina": r.pagina,
            "contenido": r.contenido,
            "score": r.score,
        }
        for r in resultados
    ]
    return {"contexto_rag": contexto}


def _extraer_inmueble_id(texto: str) -> str | None:
    """Extrae un identificador `inmueble_NNN` del texto; None si no aparece."""
    match = re.search(r"\binmueble[_\s-]+(\d+)\b", texto, re.IGNORECASE)
    if not match:
        return None
    return f"inmueble_{match.group(1)}"


def _resultado_herramienta(
    herramienta: str,
    respuesta_final: str | None = None,
    *,
    requiere_aprobacion: bool = False,
    id_aprobacion_pendiente: str | None = None,
    citas: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Arma el estado de salida común de los nodos de herramientas."""
    resultado: dict[str, Any] = {
        "herramienta_a_ejecutar": herramienta,
        "requiere_aprobacion": requiere_aprobacion,
    }
    if respuesta_final is not None:
        resultado["respuesta_final"] = respuesta_final
    if id_aprobacion_pendiente is not None:
        resultado["id_aprobacion_pendiente"] = id_aprobacion_pendiente
    if citas is not None:
        resultado["citas"] = citas
    return resultado


def _ejecutar_calcular_costo(
    use_cases: CasosDeUso, consulta: str, parametros: dict[str, Any]
) -> dict[str, Any]:
    inmueble_id = parametros.get("inmueble_id") or _extraer_inmueble_id(consulta)
    if not inmueble_id:
        return _resultado_herramienta(
            Intencion.CALCULAR_COSTO.value,
            "Para calcular el costo necesito el ID del inmueble "
            "(por ejemplo, inmueble_001).",
        )
    try:
        resultado = use_cases.calcular_costo.ejecutar(inmueble_id)
    except (DomainError, ValueError) as exc:
        return _resultado_herramienta(
            Intencion.CALCULAR_COSTO.value, f"No pude calcular el costo: {exc}"
        )
    return _resultado_herramienta(Intencion.CALCULAR_COSTO.value, resultado.detalle)


def _ejecutar_verificar_clausula(
    use_cases: CasosDeUso, consulta: str, parametros: dict[str, Any]
) -> dict[str, Any]:
    texto_clausula = parametros.get("texto_clausula") or consulta
    contrato_id = parametros.get("contrato_id")
    if not contrato_id:
        return _resultado_herramienta(
            Intencion.VERIFICAR_CLAUSULA.value,
            "Para verificar la cláusula necesito el ID del contrato "
            "(por ejemplo, contrato_001).",
        )
    try:
        resultado = use_cases.verificar_clausula.ejecutar(contrato_id, texto_clausula)
    except (DomainError, ValueError) as exc:
        return _resultado_herramienta(
            Intencion.VERIFICAR_CLAUSULA.value,
            f"No pude verificar la cláusula: {exc}",
        )
    return _resultado_herramienta(
        Intencion.VERIFICAR_CLAUSULA.value,
        resultado.explicacion,
        citas=resultado.citas,
    )


def _parsear_fecha_propuesta(fecha_raw: Any) -> datetime:
    if isinstance(fecha_raw, datetime):
        return fecha_raw
    return datetime.fromisoformat(str(fecha_raw).replace("Z", "+00:00"))


def _ejecutar_agendar_visita(
    use_cases: CasosDeUso, consulta: str, parametros: dict[str, Any]
) -> dict[str, Any]:
    herramienta = Intencion.AGENDAR_VISITA.value
    inmueble_id = parametros.get("inmueble_id") or _extraer_inmueble_id(consulta)
    solicitante_id = parametros.get("solicitante_id")
    fecha_raw = parametros.get("fecha_propuesta")
    if not inmueble_id or not solicitante_id or not fecha_raw:
        return _resultado_herramienta(
            herramienta,
            "Para agendar una visita necesito inmueble_id, solicitante_id y "
            "fecha_propuesta (formato ISO 8601, por ejemplo 2030-02-10T10:00:00) "
            "en los parámetros.",
        )
    try:
        fecha = _parsear_fecha_propuesta(fecha_raw)
        resultado = use_cases.agendar_visita.ejecutar(
            inmueble_id=inmueble_id,
            solicitante_id=solicitante_id,
            fecha_propuesta=fecha,
        )
    except (DomainError, ValueError) as exc:
        return _resultado_herramienta(
            herramienta, f"No se pudo agendar la visita: {exc}"
        )
    # La visita queda pendiente y se crea la solicitud de aprobación humana
    return _resultado_herramienta(
        herramienta,
        requiere_aprobacion=True,
        id_aprobacion_pendiente=resultado.id_solicitud_aprobacion,
    )


def nodo_tools_ejecutor(
    state: AgentState, use_cases: CasosDeUso
) -> dict[str, Any]:
    """Ejecuta la herramienta de dominio correspondiente según la intención."""
    intencion = state.get("intencion")
    consulta = state.get("consulta_original", "")
    parametros = state.get("parametros") or {}

    if intencion == Intencion.CALCULAR_COSTO.value:
        return _ejecutar_calcular_costo(use_cases, consulta, parametros)
    if intencion == Intencion.VERIFICAR_CLAUSULA.value:
        return _ejecutar_verificar_clausula(use_cases, consulta, parametros)
    if intencion == Intencion.AGENDAR_VISITA.value:
        return _ejecutar_agendar_visita(use_cases, consulta, parametros)
    return {"herramienta_a_ejecutar": None}


def nodo_human_in_loop(state: AgentState) -> dict[str, Any]:
    """Punto de aprobación humana: informa la solicitud pendiente creada por la herramienta."""
    if not state.get("requiere_aprobacion"):
        return {}

    solicitud_id = state.get("id_aprobacion_pendiente")
    return {
        "id_aprobacion_pendiente": solicitud_id,
        "respuesta_final": (
            "Tu solicitud de visita quedó registrada como pendiente de aprobación humana "
            f"(solicitud {solicitud_id}). Un humano debe aprobarla con "
            f"POST /aprobar/{solicitud_id} o rechazarla con "
            f"POST /rechazar/{solicitud_id} antes de que quede confirmada."
        ),
    }


def nodo_responder(state: AgentState, llm: LLMPort) -> dict[str, Any]:
    """Genera la respuesta final (o reutiliza la que ya dejó una herramienta)."""
    if state.get("respuesta_final"):
        return {"mensajes": [AIMessage(content=state["respuesta_final"])]}

    if state.get("intencion") == Intencion.SALUDO.value:
        saludo = (
            "Hola. Soy el asistente de alquileres: puedo responder consultas sobre "
            "contratos y normativa vigente de alquileres (Código Civil y Comercial), "
            "calcular el costo mensual del inquilino de un inmueble, verificar "
            "cláusulas y agendar visitas (con aprobación humana)."
        )
        return {
            "respuesta_final": saludo,
            "citas": [],
            "mensajes": [AIMessage(content=saludo)],
        }

    contexto = state.get("contexto_rag", [])
    consulta = state.get("consulta_original", "")

    if not contexto:
        return {
            "respuesta_final": MENSAJE_SIN_INFORMACION_AGENTE,
            "citas": [],
            "mensajes": [AIMessage(content=MENSAJE_SIN_INFORMACION_AGENTE)],
        }

    contexto_texto = formatear_contexto(
        (
            (c["documento"], c["pagina"], c["contenido"])
            for c in contexto
        ),
        separador="\n",
    )
    mensajes = construir_mensajes_rag(consulta, contexto_texto)
    respuesta = llm.generar(mensajes, temperatura=0.2)
    citas = [{"documento": c["documento"], "pagina": c["pagina"]} for c in contexto]
    return {
        "respuesta_final": respuesta,
        "citas": citas,
        "mensajes": [AIMessage(content=respuesta)],
    }
