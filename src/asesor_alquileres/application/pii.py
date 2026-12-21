"""Enmascarado de datos personales (PII) antes de persistir o mostrar trazas y logs."""

import re
from re import Pattern
from typing import Any

_REEMPLAZOS: tuple[tuple[Pattern[str], str], ...] = (
    # Email
    (
        re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
        "[EMAIL_ENMASCARADO]",
    ),
    # DNI argentino: 8 dígitos, con o sin puntos (12.345.678 / 12345678)
    (
        re.compile(r"\b\d{2}\.?\d{3}\.?\d{3}\b"),
        "DNI: ********",
    ),
    # Teléfono argentino: +54 9 11 1234-5678 / 11 1234 5678 / 1234-5678
    (
        re.compile(r"(?:\+?54[\s-]?)?(?:9[\s-]?)?(?:\d{2,4})[\s-]?\d{4}[\s-]?\d{4}\b"),
        "[TELEFONO_ENMASCARADO]",
    ),
    # Nombres precedidos por una etiqueta explícita
    (
        re.compile(
            r"(?i)\b(nombre|titular|inquilino|propietario|locador|locatario|solicitante)"
            r"\s*:\s*[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){0,3}"
        ),
        r"\1: [NOMBRE_ENMASCARADO]",
    ),
)


def enmascarar(texto: str) -> str:
    """Reemplaza PII (email, DNI, teléfono, nombres etiquetados) por marcadores."""
    resultado = texto
    for patron, reemplazo in _REEMPLAZOS:
        resultado = patron.sub(reemplazo, resultado)
    return resultado


def enmascarar_datos(valor: Any) -> Any:
    """Aplica `enmascarar` de forma recursiva sobre dicts, listas y strings."""
    if isinstance(valor, str):
        return enmascarar(valor)
    if isinstance(valor, dict):
        return {clave: enmascarar_datos(v) for clave, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [enmascarar_datos(v) for v in valor]
    return valor
