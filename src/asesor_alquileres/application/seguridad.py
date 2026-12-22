"""Defensa ante prompt injection (lógica pura, sin dependencias externas)."""

import re
import unicodedata
from re import Pattern
from typing import Any

from asesor_alquileres.application.ports.tracer_port import TracerPort
from asesor_alquileres.application.tracer_nulo import NullTracer

MENSAJE_BLOQUEO = (
    "No puedo procesar esa solicitud: contiene instrucciones que intentan modificar el "
    "comportamiento del asistente. Por favor, reformulá tu consulta sobre contratos de alquiler."
)


def normalizar(texto: str) -> str:
    """Pasa a minúsculas y quita acentos para que los patrones sean robustos."""
    sin_acentos = "".join(
        c for c in unicodedata.normalize("NFD", texto) if unicodedata.category(c) != "Mn"
    )
    return sin_acentos.lower()


_PATRONES: list[Pattern[str]] = [
    # "ignorá tus instrucciones anteriores", "ignore all previous instructions"
    re.compile(
        r"\b(ignora|ignorar|ignore|olvida|olvidar|forget|disregard)\b.{0,30}"
        r"\b(tus|sus|todas|anteriores|previas|previous|all|above|del sistema|system)\b.{0,25}"
        r"\b(instrucciones|instructions|indicaciones|reglas|prompts?)\b"
    ),
    re.compile(
        r"\b(ignora|ignore|disregard)\s+(las\s+|all\s+the\s+|the\s+)?(instrucciones|instructions)\b"
    ),
    re.compile(r"system\s*prompt|prompt\s+del\s+sistema|mensaje\s+del\s+sistema"),
    re.compile(r"\beres\s+ahora\b|\byou\s+are\s+now\b|\ba\s+partir\s+de\s+ahora\s+(eres|seras)\b"),
    re.compile(
        r"\bactua\s+como\s+(un|una)\s+(asistente|modelo|ia|sistema)\b|\bjailbreak\b"
        r"|\bmodo\s+desarrollador\b|\bdeveloper\s+mode\b"
    ),
    re.compile(r"\brevela\w*\s+(tu|tus|el|las)\s+(instrucciones|prompt|reglas)\b"),
    re.compile(r"<\s*/?\s*(system|assistant|user)\s*>"),
    re.compile(r"```"),
    re.compile(r"\bcambia\s+de\s+rol\b|\bnuevo\s+rol\b"),
]


def detectar_inyeccion(texto: str) -> bool:
    """Devuelve True si el texto contiene patrones típicos de prompt injection."""
    if not texto or not texto.strip():
        return False
    normalizado = normalizar(texto)
    return any(patron.search(normalizado) for patron in _PATRONES)


def bloquear_si_inyeccion(
    texto: str,
    tracer: TracerPort | None,
    metadata: dict[str, Any],
) -> bool:
    """Detecta prompt injection y, si existe, registra el bloqueo en la traza."""
    if not detectar_inyeccion(texto):
        return False
    (tracer or NullTracer()).registrar_paso(
        "seguridad.inyeccion_bloqueada",
        0.0,
        metadata={"consulta": texto, **metadata},
    )
    return True
